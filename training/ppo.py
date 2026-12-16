"""PPO training (or REINFORCE to compare).

    python -m training.ppo --init runs/bc/policy.pt --out runs/ppo
    python -m training.ppo --algo reinforce --out runs/reinforce

PPO: GAE + several epochs with the clipped ratio. REINFORCE: Monte Carlo return, one step.
When a chunk is cut by the step limit we bootstrap with gamma * V(last state).
"""

import argparse
import csv
import json
import os
import shutil
import time
from collections import deque
from functools import partial

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from stk_actor.features import DEFAULT_FEATURES
from stk_actor.model import ActorCritic, load_checkpoint, save_checkpoint
from training.assets import ensure_assets
from training.train_env import TrainEnv


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["ppo", "reinforce"], default="ppo")
    p.add_argument("--out", default="runs/ppo")
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--num-envs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="parallel races (default: CPU cores - 1)")
    p.add_argument("--rollout-steps", type=int, default=512, help="steps per env per update")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--init-log-std", type=float, default=None,
                   help="initial log std (default -0.5; kept from the checkpoint with --init)")
    p.add_argument("--init", default=None, help="checkpoint to start from (e.g. behavioural cloning)")
    p.add_argument("--min-log-std", type=float, default=-1.6,
                   help="floor of the policy log std (-1.6 = std 0.2): keeps exploring; "
                        "without it the std collapsed to 0.05 and learning stalled")
    p.add_argument("--target-kl", type=float, default=0.03,
                   help="stop the epochs of an update once the KL exceeds this (0 = off)")
    p.add_argument("--critic-warmup", type=int, default=0,
                   help="first updates train only the critic (avoids wrecking a BC actor)")
    # environment
    p.add_argument("--tracks", nargs="*", default=None, help="default: the 17 ML-Arena tracks")
    p.add_argument("--num-kart", type=int, default=4)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--random-start-prob", type=float, default=0.7)
    p.add_argument("--chunk-steps", type=int, default=300)
    p.add_argument("--item-mode", default="attack", choices=["none", "asap", "attack", "bagging"])
    p.add_argument("--use-drift", action="store_true", help="drift rule in sharp turns")
    p.add_argument("--learned-buttons", nargs="*", default=[], help="e.g. drift nitro")
    p.add_argument("--features-off", nargs="*", default=[], help=f"groups to remove: {list(DEFAULT_FEATURES)}")
    p.add_argument("--features-on", nargs="*", default=[], help="groups to add, e.g. misc last_drift")
    p.add_argument("--n-paths", type=int, default=5, help="track segments seen ahead (max 20)")
    p.add_argument("--overtake-bonus", type=float, default=1.0, help="reward per place gained")
    p.add_argument("--offroad-penalty", type=float, default=0.05,
                   help="penalty per step off the road (0 lets the agent cut corners / find shortcuts)")
    p.add_argument("--boost-bonus", type=float, default=0.0,
                   help="reward when a skid ends with a real speed boost (0 = off; try 0.5)")
    p.add_argument("--line-coef", type=float, default=0.0,
                   help="penalty for being far from the world-record racing line (try 0.05)")
    p.add_argument("--skid-match", type=float, default=0.0,
                   help="+/- reward for skidding where the world-record holder skids (try 0.02)")
    p.add_argument("--min-acc", type=float, default=0.0, help="throttle floor (1.0 = always full throttle)")
    p.add_argument("--item-bonus", type=float, default=0.0, help="reward for picking an item box / nitro (try 1.0)")
    p.add_argument("--boost-offroad-free", action="store_true",
                   help="no off-road penalty while going faster than the kart's normal top speed (boost)")
    p.add_argument("--drift-logit", type=float, default=None,
                   help="reset the learned drift button to this logit (0 = 50%%) so that it explores again")
    p.add_argument("--drift-source", choices=["policy", "rule", "pilot"], default="policy",
                   help="rule = skids started by the curvature rule (the policy learns to steer in them)")
    p.add_argument("--skid-start-curv", type=float, default=0.4)
    p.add_argument("--skid-min-hold", type=int, default=12, help="steps a skid is held at least (30 = red boost)")
    p.add_argument("--skid-max-hold", type=int, default=35)
    p.add_argument("--pilot-start", type=float, default=0.5, help="SkidPilot: turn rate needed to start a skid")
    p.add_argument("--pilot-edge", type=float, default=0.6, help="SkidPilot: stop the skid this close to the edge")
    p.add_argument("--pilot-min-hold", type=int, default=12, help="SkidPilot: min skid length in steps")
    p.add_argument("--pilot-residual", type=float, default=0.0,
                   help="weight of the network's steering added to the SkidPilot's during skids (0 = off, try 0.2)")
    p.add_argument("--skid-force", action="store_true",
                   help="with --drift-source rule: skid in every sharp turn, the policy must learn to steer in skids")
    p.add_argument("--bad-item-penalty", type=float, default=0.0,
                   help="penalty for driving over a banana / bubble gum (try 2.0)")
    p.add_argument("--gap-coef", type=float, default=0.0,
                   help="reward for metres gained on the leader (or on the second when first), try 0.05")
    p.add_argument("--spread-prob", type=float, default=0.5,
                   help="share of random-start chunks where the bots are teleported around the learner")
    # league: races against older versions
    p.add_argument("--league-prob", type=float, default=0.0, help="share of league races")
    p.add_argument("--pool-dir", default=None, help="default: <out>/pool")
    p.add_argument("--pool-init", nargs="*", default=[], help="checkpoints put in the pool at start")
    p.add_argument("--pool-every", type=int, default=10, help="updates between snapshots")
    p.add_argument("--pool-max", type=int, default=20, help="snapshots kept in the pool")
    p.add_argument("--opp-bot", type=float, default=0.3, help="prob. that an opponent is an STK bot")
    p.add_argument("--opp-heuristic", type=float, default=0.1, help="prob. of the heuristic driver")
    p.add_argument("--anneal-lr", action="store_true", help="learning rate decays linearly to 0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=20, help="updates between checkpoints")
    args = p.parse_args(argv)
    if args.algo == "reinforce":
        args.gae_lambda, args.epochs, args.minibatches = 1.0, 1, 1
    return args


def make_env(env_kwargs):
    import pystk2_gymnasium  # noqa: F401

    return TrainEnv(**env_kwargs)


def main(argv=None):
    args = parse_args(argv)
    ensure_assets()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

    if args.init:
        model, ckpt = load_checkpoint(args.init)
        feature_config = ckpt["feature_config"]
        learned_buttons = ckpt["learned_buttons"]
        model.train()
    else:
        feature_config = {**DEFAULT_FEATURES, **{g: False for g in args.features_off},
                          **{g: True for g in args.features_on}, "n_paths": args.n_paths}
        learned_buttons = args.learned_buttons
        model = None

    pool_dir = args.pool_dir or os.path.join(args.out, "pool")
    if args.league_prob > 0:
        os.makedirs(pool_dir, exist_ok=True)
        for i, ck in enumerate(args.pool_init):
            shutil.copy(ck, os.path.join(pool_dir, f"init_{i}.pt"))
    env_kwargs = dict(
        league_prob=args.league_prob, pool_dir=pool_dir, opp_bot=args.opp_bot,
        opp_heuristic=args.opp_heuristic, overtake_bonus=args.overtake_bonus,
        spread_prob=args.spread_prob, offroad_penalty=args.offroad_penalty,
        boost_bonus=args.boost_bonus, line_coef=args.line_coef, skid_match=args.skid_match,
        min_acc=args.min_acc, item_bonus=args.item_bonus,
        boost_offroad_free=args.boost_offroad_free, bad_item_penalty=args.bad_item_penalty,
        gap_coef=args.gap_coef,
        rule_kwargs={"drift_source": args.drift_source, "skid_start_curv": args.skid_start_curv,
                     "skid_force": args.skid_force, "skid_min_hold": args.skid_min_hold,
                     "skid_max_hold": args.skid_max_hold, "pilot_start": args.pilot_start,
                     "pilot_edge": args.pilot_edge, "pilot_min_hold": args.pilot_min_hold,
                     "pilot_residual": args.pilot_residual},
        tracks=args.tracks, num_kart=args.num_kart, difficulty=args.difficulty,
        random_start_prob=args.random_start_prob, chunk_steps=args.chunk_steps,
        item_mode=args.item_mode, use_drift=args.use_drift,
        learned_buttons=learned_buttons, feature_config=feature_config,
    )
    envs = gym.vector.AsyncVectorEnv(
        [partial(make_env, env_kwargs) for _ in range(args.num_envs)],
        context="spawn", shared_memory=False,
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    n_obs = envs.single_observation_space.shape[0]
    n_act = envs.single_action_space.shape[0]
    if model is None:
        model = ActorCritic(n_obs, learned_buttons, args.hidden,
                            -0.5 if args.init_log_std is None else args.init_log_std)
    elif args.init_log_std is not None:
        with torch.no_grad():
            model.log_std.fill_(args.init_log_std)
    with torch.no_grad():  # if the std collapsed, bring it back up
        model.log_std.clamp_(min=args.min_log_std)
    if args.drift_logit is not None and "drift" in model.learned_buttons:
        i = 2 + model.learned_buttons.index("drift")
        last = [m for m in model.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():  # reset the drift button to ~50% so it tries again
            last.weight[i].mul_(0.1)
            last.bias[i] = args.drift_logit
    assert model.n_features == n_obs, "feature configuration does not match the checkpoint"
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "feature_config": feature_config, "n_features": n_obs}, f, indent=2)
    extra = {"use_drift": args.use_drift, "drift_source": args.drift_source, "skid_start_curv": args.skid_start_curv, "skid_force": args.skid_force, "skid_min_hold": args.skid_min_hold, "skid_max_hold": args.skid_max_hold, "pilot_start": args.pilot_start, "pilot_edge": args.pilot_edge, "pilot_min_hold": args.pilot_min_hold, "pilot_residual": args.pilot_residual, "item_mode": args.item_mode, "algo": args.algo}

    T, N = args.rollout_steps, args.num_envs
    obs_buf = torch.zeros(T, N, n_obs)
    act_buf = torch.zeros(T, N, n_act)
    logp_buf = torch.zeros(T, N)
    rew_buf = torch.zeros(T, N)
    done_buf = torch.zeros(T, N)
    val_buf = torch.zeros(T, N)

    log_file = open(os.path.join(args.out, "log.csv"), "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["update", "steps", "fps", "ep_return", "progress_per_100_steps", "race_position",
                  "league_position", "races_finished", "offroad_frac", "policy_loss", "value_loss", "entropy", "std",
                  "approx_kl", "epochs", "drift_frac", "boosts_per_100_steps"])

    ep_returns = deque(maxlen=50)
    ep_speed = deque(maxlen=50)
    race_pos = deque(maxlen=20)
    race_done = deque(maxlen=20)
    league_pos = deque(maxlen=20)
    cur_ret = np.zeros(N)
    offroad = deque(maxlen=5000)
    drifting = deque(maxlen=5000)
    boosts = deque(maxlen=5000)

    obs, _ = envs.reset(seed=args.seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    n_updates = args.total_steps // (T * N)
    global_step, t0 = 0, time.time()

    for update in range(1, n_updates + 1):
        model.eval()
        for t in range(T):
            with torch.no_grad():
                a, logp, _, v = model.act(obs)
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, a, logp, v
            next_obs, rew, term, trunc, infos = envs.step(a.numpy())
            rew = rew.astype(np.float32)
            global_step += N
            cur_ret += rew

            final_mask = infos.get("_final_obs", np.zeros(N, dtype=bool))
            if final_mask.any():
                fi = infos["final_info"]
                for i in np.nonzero(final_mask)[0]:
                    if trunc[i] and not term[i]:  # chunk was cut, bootstrap with V
                        fo = torch.as_tensor(infos["final_obs"][i], dtype=torch.float32).unsqueeze(0)
                        with torch.no_grad():
                            rew[i] += args.gamma * model.value(fo).item()
                    ep_returns.append(cur_ret[i])
                    cur_ret[i] = 0.0
                    ep_speed.append(100.0 * fi["progress"][i] / max(fi["steps"][i], 1))
                    if fi["league"][i]:
                        league_pos.append(fi["position"][i])
                    elif not fi["random_start"][i]:
                        race_pos.append(fi["position"][i])
                        race_done.append(fi["finished"][i])
            if "on_road" in infos:
                m = infos.get("_on_road", np.ones(N, dtype=bool))
                offroad.extend((~infos["on_road"][m].astype(bool)).tolist())
            if "drifting" in infos:
                m = infos.get("_drifting", np.ones(N, dtype=bool))
                drifting.extend(infos["drifting"][m].astype(bool).tolist())
                boosts.extend(infos["boost"][m].astype(bool).tolist())

            rew_buf[t] = torch.as_tensor(rew)
            done_buf[t] = torch.as_tensor(np.logical_or(term, trunc), dtype=torch.float32)
            obs = torch.as_tensor(next_obs, dtype=torch.float32)

        if args.anneal_lr:
            for g in optim.param_groups:
                g["lr"] = args.lr * (1.0 - (update - 1) / n_updates)

        with torch.no_grad():
            next_val = model.value(obs)
        adv = torch.zeros(T, N)
        last = torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_val if t == T - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + args.gamma * nv * nonterm - val_buf[t]
            last = delta + args.gamma * args.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + val_buf

        b_obs, b_act = obs_buf.reshape(-1, n_obs), act_buf.reshape(-1, n_act)
        b_logp, b_adv, b_ret = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)

        model.train()
        idx = np.arange(T * N)
        mb_size = (T * N) // args.minibatches
        stats = []
        epochs_done = 0
        for _ in range(args.epochs):
            epoch_kl = []
            np.random.shuffle(idx)
            for start in range(0, T * N, mb_size):
                mb = idx[start:start + mb_size]
                new_logp, ent, v = model.evaluate(b_obs[mb], b_act[mb])
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                log_ratio = new_logp - b_logp[mb]
                ratio = log_ratio.exp()
                if args.algo == "ppo":
                    pg_loss = torch.max(-mb_adv * ratio,
                                        -mb_adv * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                else:  # REINFORCE with baseline
                    pg_loss = -(new_logp * mb_adv).mean()
                v_loss = 0.5 * (v - b_ret[mb]).pow(2).mean()
                if update <= args.critic_warmup:  # warmup: only train the critic
                    loss = args.vf_coef * v_loss
                else:
                    loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent.mean()
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optim.step()
                with torch.no_grad():
                    model.log_std.clamp_(min=args.min_log_std)
                    kl = ((ratio - 1) - log_ratio).mean().item()
                stats.append((pg_loss.item(), v_loss.item(), ent.mean().item(), kl))
                epoch_kl.append(kl)
            epochs_done += 1
            if args.algo == "ppo" and args.target_kl > 0 and np.mean(epoch_kl) > args.target_kl:
                break  # KL too big, stop the epochs here

        pl, vl, en, kl = np.mean(stats, axis=0)
        fps = global_step / (time.time() - t0)
        row = [update, global_step, round(fps),
               round(float(np.mean(ep_returns)), 3) if ep_returns else "",
               round(float(np.mean(ep_speed)), 2) if ep_speed else "",
               round(float(np.mean(race_pos)), 2) if race_pos else "",
               round(float(np.mean(league_pos)), 2) if league_pos else "",
               round(float(np.mean(race_done)), 2) if race_done else "",
               round(float(np.mean(offroad)), 3) if offroad else "",
               round(pl, 4), round(vl, 4), round(en, 3),
               round(float(model.log_std.detach().exp().mean()), 3), round(kl, 4), epochs_done,
               round(float(np.mean(drifting)), 3) if drifting else "",
               round(100 * float(np.mean(boosts)), 2) if boosts else ""]
        log.writerow(row)
        log_file.flush()
        print(f"[{args.algo}] update {update}/{n_updates} steps {global_step} fps {fps:.0f} "
              f"return {row[3]} progress/100 steps {row[4]} race pos {row[5]} league pos {row[6]} "
              f"offroad {row[8]} std {row[12]} kl {row[13]} epochs {row[14]} drift {row[15]} boosts/100 {row[16]}", flush=True)

        if args.league_prob > 0 and update % args.pool_every == 0:
            tmp = os.path.join(pool_dir, "tmp_snapshot")  # write then rename, so nobody reads a half written file
            save_checkpoint(tmp, model, feature_config, extra)
            os.replace(tmp, os.path.join(pool_dir, f"snap_{global_step:010d}.pt"))
            snaps = sorted(f for f in os.listdir(pool_dir) if f.startswith("snap_"))
            for old in snaps[:-args.pool_max]:
                os.remove(os.path.join(pool_dir, old))

        if update % args.save_every == 0 or update == n_updates:
            save_checkpoint(os.path.join(args.out, "policy.pt"), model, feature_config, extra)
            save_checkpoint(os.path.join(args.out, f"policy_{global_step}.pt"), model, feature_config, extra)

    envs.close()
    log_file.close()


if __name__ == "__main__":
    main()
