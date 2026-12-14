"""Evaluate the last checkpoints of a run and keep the best one.

    python -m training.select_best runs/mac_pilot --races 68 --out runs/best_pilot.pt
"""

import argparse
import csv
import glob
import os
import shutil

from training.evaluate import run_eval


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directories and/or checkpoint files")
    p.add_argument("--opponents", nargs="*", default=[])
    p.add_argument("--races", type=int, default=68)
    p.add_argument("--last", type=int, default=8, help="only the last N checkpoints of each run")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", default="best.pt")
    p.add_argument("--table", default="select_best.csv")
    args = p.parse_args(argv)

    candidates = []
    for r in args.runs:
        if os.path.isdir(r):
            files = sorted(glob.glob(os.path.join(r, "policy_*.pt")),
                           key=lambda f: int(os.path.basename(f)[7:-3]))
            candidates += files[-args.last:]
        else:
            candidates.append(r)

    rows = []
    for ck in candidates:
        s, _ = run_eval(ck, args.opponents, races=args.races, workers=args.workers)
        rows.append(s)
        print(f"{ck}: points {s['points']}  position {s['mean_position']} ± {s['sem_position']}  "
              f"wins {s['win_rate']:.0%}  time {s['mean_time_s']} s", flush=True)

    rows.sort(key=lambda s: (-s["points"], s["mean_time_s"] or 1e9))
    with open(args.table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copy(rows[0]["agent"], args.out)
    print(f"\nbest: {rows[0]['agent']} ({rows[0]['points']} points) -> {args.out}")


if __name__ == "__main__":
    main()
