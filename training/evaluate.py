"""Evaluate an agent on full races (1 lap, 4 karts, ML-Arena rules).

    python -m training.evaluate --agent runs/best_pilot.pt --races 68
    python -m training.evaluate --agent A.pt --opponents B.pt B.pt B.pt   # head to head

Same seeds and tracks every time so results can be compared.
Points like ML-Arena: 4 - rank.
"""

import argparse
import csv
import os
import time
from multiprocessing import get_context

import numpy as np

AFTER_FIRST_FINISH = 600
_ENV = None


def _race_worker(job):
    i, track, seed, a = job
    import pystk2_gymnasium  # noqa: F401
    from pystk2_gymnasium import AgentSpec
    from pystk2_gymnasium.envs import STKRaceMultiEnv

    from stk_actor.policy import Controller

    global _ENV
    specs = [a["agent"]] + list(a["opponents"])
    if _ENV is None:
        _ENV = STKRaceMultiEnv(agents=[AgentSpec(name=f"k{j}", kart=(a["kart"] if j == 0 else ""))
                                       for j in range(len(specs))],
                               use_subprocess=False, num_kart=a["num_kart"],
                               difficulty=a["difficulty"], laps=a["laps"], max_paths=20)
    env = _ENV
    env.default_track = track
    ctrls = []
    for j, spec in enumerate(specs):
        ctrls.append(Controller(checkpoint=None if spec == "heuristic" else spec,
                                item_mode=a["item_mode"] if j == 0 else "attack",
                                use_drift=a["use_drift"] if j == 0 else None,
                                **(a["rule_kwargs"] if j == 0 else {})))
    obs, _ = env.reset(seed=seed)
    for c in ctrls:
        c.rules.track_length = env.track.length * a["laps"]
        c.reset()

    first_finish, position, finished, steps = None, a["num_kart"], False, 0
    for steps in range(1, a["max_steps"] + 1):
        actions = {str(j): c.act_pystk(obs[str(j)]) for j, c in enumerate(ctrls)}
        obs, _, _, _, info = env.step(actions)
        position = int(info["infos"]["0"]["position"])
        if info["terminated"]["0"]:
            finished = True
            break
        if first_finish is None and any(k.has_finished_race for k in env.world.karts):
            first_finish = steps
        if first_finish is not None and steps - first_finish >= AFTER_FIRST_FINISH:
            break
    return {"race": i, "track": track, "position": position, "finished": finished,
            "kart_type": str(obs["0"].get("kart_type", "")) if isinstance(obs, dict) else "",
            "time_s": steps * 0.1, "start_rank": env.kart_indices[0] + 1}


def run_eval(agent, opponents=(), item_mode="attack", drift="auto", races=34, tracks=None,
             num_kart=4, difficulty=2, laps=1, max_steps=3000, workers=2, seed=1000, kart="",
             rule_kwargs=None):
    # run the races, return summary + per race results
    from training.assets import ensure_assets
    from training.train_env import ARENA_TRACKS

    ensure_assets()

    tracks = tracks or ARENA_TRACKS
    a = {"agent": agent, "opponents": list(opponents), "item_mode": item_mode,
         "use_drift": {"auto": None, "on": True, "off": False}[drift],
         "num_kart": num_kart, "difficulty": difficulty, "laps": laps, "max_steps": max_steps,
         "kart": kart, "rule_kwargs": rule_kwargs or {}}
    jobs = [(i, tracks[i % len(tracks)], seed + i, a) for i in range(races)]
    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(_race_worker, jobs, chunksize=1)
    pos = np.array([r["position"] for r in res])
    fin = np.array([r["finished"] for r in res])
    times = np.array([r["time_s"] for r in res if r["finished"]])
    summary = {
        "agent": agent, "opponents": " ".join(map(str, opponents)) or "3 bots",
        "item_mode": item_mode, "drift": drift, "races": len(res),
        "mean_position": round(float(pos.mean()), 3),
        "sem_position": round(float(pos.std() / np.sqrt(len(pos))), 3),
        "points": round(float((num_kart - pos).mean()), 3),
        "win_rate": round(float((pos == 1).mean()), 3),
        "finish_rate": round(float(fin.mean()), 3),
        "mean_time_s": round(float(times.mean()), 1) if len(times) else "",
    }
    return summary, res


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", default="heuristic", help="'heuristic' or a checkpoint path")
    p.add_argument("--opponents", nargs="*", default=[],
                   help="up to 3 opponents: checkpoint paths or 'heuristic' (others are STK bots)")
    p.add_argument("--item-mode", default="attack", choices=["none", "asap", "attack", "bagging"])
    p.add_argument("--drift", choices=["auto", "on", "off"], default="auto",
                   help="auto = heuristic on, policy as trained")
    p.add_argument("--races", type=int, default=34)
    p.add_argument("--tracks", nargs="*", default=None, help="default: the 17 ML-Arena tracks")
    p.add_argument("--num-kart", type=int, default=4)
    p.add_argument("--difficulty", type=int, default=2)
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--kart", default="", help="kart of our agent (default: STK default)")
    p.add_argument("--rule", nargs="*", default=[], help="rule parameters, e.g. skid_min_hold=12")
    p.add_argument("--label", default=None)
    p.add_argument("--results", default="results.csv")
    args = p.parse_args(argv)

    t0 = time.time()
    summary, res = run_eval(args.agent, args.opponents, args.item_mode, args.drift, args.races,
                            args.tracks, args.num_kart, args.difficulty, args.laps,
                            args.max_steps, args.workers, args.seed, args.kart,
                            {k: _num(v) for k, v in (r.split("=") for r in args.rule)})
    summary = {"label": args.label or os.path.basename(str(args.agent)), **summary}
    print(f"\n{summary['label']} vs {summary['opponents']}: position {summary['mean_position']} "
          f"± {summary['sem_position']}  points {summary['points']}  wins {summary['win_rate']:.0%}  "
          f"finished {summary['finish_rate']:.0%}  time {summary['mean_time_s']} s  "
          f"({time.time() - t0:.0f} s)")
    by_track = {}
    for r in res:
        by_track.setdefault(r["track"], []).append(r["position"])
    for t, ps in sorted(by_track.items()):
        print(f"  {t:20s} {np.mean(ps):.2f}")

    new = not os.path.exists(args.results)
    with open(args.results, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)


if __name__ == "__main__":
    main()
