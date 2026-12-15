"""Experiment: inverse dynamics model (VPT idea).

Goal: turn the world record replays into actions of OUR kart.
1. collect: drive with noisy actions and record (motion, action)
2. train:   learn action = f(motion)
3. label:   apply it to the replays -> data for BC
It didn't work well (see README).
"""
import argparse
import math
import os
from multiprocessing import Pool

import numpy as np

DT = 0.1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def motion_features(pos, yaw, skid):
    # motion around each step -> features
    T = len(pos)
    out = []
    for t in range(1, T - 2):
        f = np.array([math.sin(yaw[t]), 0.0, math.cos(yaw[t])])
        r = np.array([math.cos(yaw[t]), 0.0, -math.sin(yaw[t])])
        row = []
        for a, b in ((t - 1, t), (t, t + 1), (t + 1, t + 2)):
            d = (pos[b] - pos[a]) / DT
            row += [d @ f / 30.0, d @ r / 30.0]
        row += [(pos[t + 1, 1] - pos[t, 1]) / DT / 10.0]
        row += [wrap(yaw[t] - yaw[t - 1]) / DT / 3.0, wrap(yaw[t + 1] - yaw[t]) / DT / 3.0,
                wrap(yaw[t + 2] - yaw[t + 1]) / DT / 3.0]
        row += [float(skid[t]), float(skid[t - 1])]
        out.append(row)
    return np.asarray(out, np.float32)


def heading(front, loc):
    d = np.asarray(front) - np.asarray(loc)
    return math.atan2(d[0], d[2])


def _collect_worker(job):
    track, steps, seed, checkpoint, difficulty = job
    from pystk2_gymnasium import AgentSpec
    from pystk2_gymnasium.envs import STKRaceEnv
    from stk_actor.policy import Controller

    rng = np.random.default_rng(seed)
    env = STKRaceEnv(agent=AgentSpec(use_ai=False), use_subprocess=False, track=track,
                     num_kart=1, laps=3, difficulty=difficulty, max_paths=20)
    ctrl = Controller(checkpoint, item_mode="none") if checkpoint else None
    X, Y = [], []
    done_steps = 0
    while done_steps < steps:
        obs, _ = env.reset(seed=int(rng.integers(2 ** 31)))
        if ctrl:
            ctrl.reset()
        pos, yaw, skid, act = [], [], [], []
        noise, drift_left, stuck = 0.0, 0, 0
        style = rng.choice(["policy", "noisy", "wild"], p=[0.3, 0.5, 0.2])
        for t in range(1500):
            k = env.world.karts[0]
            speed = float(np.linalg.norm(k.velocity))
            if ctrl:
                a = ctrl.act_pystk(obs)
                steer = float(np.asarray(a["steer"]).reshape(-1)[0])
            else:
                steer = 0.0
            noise = 0.85 * noise + rng.normal(0, {"policy": 0.05, "noisy": 0.2, "wild": 0.45}[style])
            steer = float(np.clip(steer + noise, -1, 1))
            if style == "wild" and rng.random() < 0.05:
                steer = float(rng.uniform(-1, 1))
            if drift_left > 0:
                drift_left -= 1
            elif speed > 8 and rng.random() < 0.08:
                drift_left = int(rng.integers(3, 40))
            drift = int(drift_left > 0)
            acc = 1.0 if rng.random() < 0.95 else float(rng.uniform(0, 1))
            nitro = int(rng.random() < 0.03)
            stuck = stuck + 1 if speed < 1.0 and t > 40 else 0
            action = {"steer": np.array([steer], np.float32), "acceleration": np.array([acc], np.float32),
                      "brake": 0, "drift": drift, "fire": 0, "nitro": nitro, "rescue": int(stuck > 30)}
            pos.append(np.asarray(k.location, np.float64))
            yaw.append(heading(k.front, k.location))
            skid.append(drift)
            act.append((steer, acc, drift))
            obs, _, term, trunc, _ = env.step(action)
            if stuck > 30:
                stuck = 0
            if term or trunc:
                break
        pos, yaw, skid, act = np.array(pos), np.unwrap(np.array(yaw)), np.array(skid), np.array(act)
        if len(pos) < 50:
            continue
        x = motion_features(pos, yaw, skid)
        y = act[1:len(pos) - 2]
        keep = np.linalg.norm(pos[2:len(pos) - 1] - pos[1:len(pos) - 2], axis=1) < 6.0  # drop the jumps caused by rescue
        moving = np.linalg.norm(pos[2:len(pos) - 1] - pos[1:len(pos) - 2], axis=1) > 0.3
        m = keep & moving
        X.append(x[m]); Y.append(y[m])
        done_steps += len(pos)
    env.close()
    return np.concatenate(X), np.concatenate(Y)


def collect(a):
    from .replays import ARENA
    from .assets import ensure_assets
    ensure_assets()
    tracks = a.tracks or ARENA
    per = a.steps // len(tracks)
    jobs = [(tr, per, a.seed + i, a.policy, a.difficulty) for i, tr in enumerate(tracks)]
    with Pool(a.workers) as pool:
        res = pool.map(_collect_worker, jobs)
    X = np.concatenate([r[0] for r in res]); Y = np.concatenate([r[1] for r in res])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, x=X, y=Y)
    print("saved", a.out, X.shape, "drift share", Y[:, 2].mean().round(3))


def build(n_in):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2))


def train(a):
    import torch
    d = np.load(a.data)
    x = torch.as_tensor(d["x"]); y = torch.as_tensor(d["y"][:, :2]).float()  # steer, acceleration
    torch.manual_seed(0)
    net = build(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    n = len(x); perm = torch.randperm(n); val, tr = perm[: n // 10], perm[n // 10:]
    for ep in range(a.epochs):
        sh = tr[torch.randperm(len(tr))]
        for i in range(0, len(sh), 512):
            b = sh[i:i + 512]
            loss = (net(x[b]) - y[b]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pv = net(x[val])
            err = (pv[:, 0] - y[val, 0]).abs()
            sk = x[val, -2] > 0.5
            print(f"epoch {ep + 1}/{a.epochs}  val steer MAE {err.mean():.3f} "
                  f"(skidding {err[sk].mean():.3f}, not {err[~sk].mean():.3f})  "
                  f"acc MAE {(pv[:, 1] - y[val, 1]).abs().mean():.3f}", flush=True)
    torch.save({"state_dict": net.state_dict(), "n_in": x.shape[1]}, a.out)
    print("saved", a.out)


def replay_grid(rows):
    # resample the replay every DT seconds
    t = rows[:, 0]
    ts = np.arange(t[0] + 0.5, t[-1] - 0.3, DT)
    pos = np.stack([np.interp(ts, t, rows[:, j]) for j in (1, 2, 3)], axis=1)
    i = np.clip(np.searchsorted(t, ts), 0, len(rows) - 1)
    q = rows[i, 4:8]
    x, y, z, w = q.T  # forward direction of the kart
    fx = 2 * (x * z + w * y); fz = 1 - 2 * (x * x + y * y)
    yaw = np.unwrap(np.arctan2(fx, fz))
    skid = ((rows[i, 14] >= 1) & (rows[i, 14] <= 4)).astype(np.float32)
    return ts, i, pos, yaw, skid


def label(a):
    import glob
    import torch
    from stk_actor.features import DEFAULT_FEATURES
    from stk_actor.model import from_game
    from .replays import ARENA, convert, load_replay, replay_dir

    ck = torch.load(a.idm, weights_only=True)
    net = build(ck["n_in"]); net.load_state_dict(ck["state_dict"]); net.eval()
    cfg = {**DEFAULT_FEATURES, "n_paths": a.n_paths,
           **{k: False for k in a.features_off}, **{k: True for k in a.features_on}}
    rng = np.random.default_rng(a.seed)
    Xs, Rs, Bs = [], [], []
    for tr in a.tracks or ARENA:
        f = sorted(glob.glob(f"{replay_dir()}/wr_{tr}_*.replay"))
        if not f:
            continue
        _, rows = load_replay(f[0])
        ts, idx, pos, yaw, skid = replay_grid(rows)
        mf = motion_features(pos, yaw, skid)
        with torch.no_grad():
            pred = net(torch.as_tensor(mf)).numpy()
        steer = np.clip(pred[:, 0], -1, 1); acc = np.clip(pred[:, 1], 0, 1)
        times = ts[1:len(ts) - 2]
        labels = {"times": times, "steer": steer, "acc": acc, "skid": skid[1:len(ts) - 2]}
        X, R, B, off = convert(tr, rows, cfg, a.noise, rng, labels=labels)
        raw = np.array([from_game(s, ac) for s, ac in R], np.float32)
        Xs.append(X); Rs.append(raw); Bs.append(B)
        human = np.interp(times, rows[:, 0], rows[:, 9])
        print(f"{tr:22s} {len(X):6d} samples  drift {B[:, 1].mean():.2f}  "
              f"IDM steer vs human steer: corr {np.corrcoef(steer, human)[0, 1]:+.2f}  "
              f"mean |IDM| {np.abs(steer).mean():.2f}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, x=np.concatenate(Xs), raw=np.concatenate(Rs),
                        buttons=np.concatenate(Bs), feature_config=np.array([str(cfg)]))
    print("saved", a.out, sum(len(x) for x in Xs), "samples")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--steps", type=int, default=300_000)
    c.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    c.add_argument("--policy", default="runs_example/bc_p20_drift.pt", help="base driver ('' = none)")
    c.add_argument("--difficulty", type=int, default=3, help="3 = speeds closest to the record replays")
    c.add_argument("--tracks", nargs="*", default=None)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default="runs/idm_data.npz")
    t = sub.add_parser("train")
    t.add_argument("--data", default="runs/idm_data.npz")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--out", default="runs/idm.pt")
    lb = sub.add_parser("label")
    lb.add_argument("--idm", default="runs/idm.pt")
    lb.add_argument("--out", default="runs/demos_wr_idm.npz")
    lb.add_argument("--tracks", nargs="*", default=None)
    lb.add_argument("--n-paths", type=int, default=20)
    lb.add_argument("--features-on", nargs="*", default=["misc"])
    lb.add_argument("--features-off", nargs="*", default=["last_action"])
    lb.add_argument("--noise", type=int, default=2)
    lb.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    {"collect": collect, "train": train, "label": label}[a.cmd](a)


if __name__ == "__main__":
    main()
