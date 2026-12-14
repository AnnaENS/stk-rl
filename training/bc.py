"""Behavioral cloning of the STK bot.

    python -m training.bc collect --steps 200000 --out runs/demos.npz   # record the bot
    python -m training.bc train --data runs/demos.npz --out runs/bc      # imitate it
"""

import argparse
import os
from multiprocessing import get_context

import numpy as np


def _collect_worker(job):
    seed, steps, env_kwargs = job
    import pystk2_gymnasium  # noqa: F401
    from training.train_env import TrainEnv

    env = TrainEnv(use_ai=True, **env_kwargs)
    xs, raws, buttons = [], [], []
    x, _ = env.reset(seed=seed)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    while len(xs) < steps:
        nx, _, term, trunc, info = env.step(zero)
        e = info["expert"]
        xs.append(x)
        raws.append(e["raw"])
        buttons.append([e[b] for b in ("brake", "drift", "fire", "nitro", "rescue")])
        x = nx
        if term or trunc:
            x, _ = env.reset()
    env.close()
    return np.array(xs, np.float32), np.array(raws, np.float32), np.array(buttons, np.int8)


def collect(args):
    from stk_actor.features import DEFAULT_FEATURES
    from training.assets import ensure_assets

    ensure_assets()

    feature_config = {**DEFAULT_FEATURES, **{g: False for g in args.features_off},
                      **{g: True for g in args.features_on}, "n_paths": args.n_paths}
    env_kwargs = dict(tracks=args.tracks, random_start_prob=args.random_start_prob,
                      chunk_steps=args.chunk_steps, feature_config=feature_config,
                      num_kart=args.num_kart, difficulty=args.difficulty)
    per_worker = args.steps // args.workers
    jobs = [(args.seed + i, per_worker, env_kwargs) for i in range(args.workers)]
    with get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(_collect_worker, jobs)
    x = np.concatenate([p[0] for p in parts])
    raw = np.concatenate([p[1] for p in parts])
    btn = np.concatenate([p[2] for p in parts])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, x=x, raw=raw, buttons=btn,
                        feature_config=np.array([str(feature_config)]))
    print(f"saved {len(x)} samples to {args.out}; button rates "
          f"{dict(zip(('brake', 'drift', 'fire', 'nitro', 'rescue'), btn.mean(0).round(3)))}")


def train(args):
    import ast

    import torch

    from stk_actor.model import ActorCritic, save_checkpoint

    data = np.load(args.data)
    x = torch.as_tensor(data["x"])
    raw = torch.as_tensor(data["raw"])
    btn = torch.as_tensor(data["buttons"]).float()
    feature_config = ast.literal_eval(str(data["feature_config"][0]))
    names = ("brake", "drift", "fire", "nitro", "rescue")
    b_idx = [names.index(b) for b in args.learned_buttons]

    torch.manual_seed(args.seed)
    model = ActorCritic(x.shape[1], args.learned_buttons, args.hidden)
    opt = torch.optim.Adam(model.actor.parameters(), lr=args.lr)
    n = len(x)
    perm = torch.randperm(n)
    n_val = n // 10
    val, tr = perm[:n_val], perm[n_val:]

    def loss_fn(ix):
        out = model.actor(x[ix])
        loss = (out[:, :2] - raw[ix]).pow(2).mean()
        if b_idx:
            loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(out[:, 2:], btn[ix][:, b_idx])
        return loss

    for epoch in range(args.epochs):
        model.train()
        sh = tr[torch.randperm(len(tr))]
        for i in range(0, len(sh), args.batch_size):
            loss = loss_fn(sh[i:i + args.batch_size])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            print(f"epoch {epoch + 1}/{args.epochs}  train {loss_fn(tr[:20000]).item():.4f}  "
                  f"val {loss_fn(val).item():.4f}", flush=True)

    with torch.no_grad():  # some noise so RL can still explore afterwards
        model.log_std.fill_(args.log_std)
    os.makedirs(args.out, exist_ok=True)
    save_checkpoint(os.path.join(args.out, "policy.pt"), model, feature_config,
                    {"use_drift": False, "algo": "bc"})
    print("saved", os.path.join(args.out, "policy.pt"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--steps", type=int, default=200_000)
    c.add_argument("--workers", type=int, default=2)
    c.add_argument("--out", default="runs/demos.npz")
    c.add_argument("--tracks", nargs="*", default=None)
    c.add_argument("--num-kart", type=int, default=4)
    c.add_argument("--difficulty", type=int, default=2,
                   help="STK bot level used as expert (2 clones better than 3, see README)")
    c.add_argument("--random-start-prob", type=float, default=0.7)
    c.add_argument("--chunk-steps", type=int, default=300)
    c.add_argument("--features-off", nargs="*", default=[])
    c.add_argument("--features-on", nargs="*", default=[], help="e.g. misc last_drift")
    c.add_argument("--n-paths", type=int, default=5, help="track segments seen ahead (max 20)")
    c.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--data", default="runs/demos.npz")
    t.add_argument("--out", default="runs/bc")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--learned-buttons", nargs="*", default=[])
    t.add_argument("--log-std", type=float, default=-1.2)
    t.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    collect(args) if args.cmd == "collect" else train(args)


if __name__ == "__main__":
    main()
