"""Builds the folder to upload on ML-Arena: dist/stk_actor/

Example:
    python make_submissions.py --policy runs/best_pilot.pt --item-mode attack --player-name MyTeam

Then upload every file of the folder (except __init__.py) + the platform's agent.py.
Test it first:
    pystk2 race --num-karts 4 --laps 1 --max-paths 20 --max-steps 3000 --action-timeout 1 dist/stk_actor/
"""

import argparse
import os
import re
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "stk_actor")
FILES = ["pystk_actor.py", "policy.py", "features.py", "rules.py", "model.py"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default=None, help="trained checkpoint (default: heuristic)")
    p.add_argument("--item-mode", default="attack", choices=["none", "asap", "attack", "bagging"])
    p.add_argument("--player-name", default="CHANGE_ME")
    p.add_argument("--out", default=os.path.join(ROOT, "dist", "stk_actor"))
    args = p.parse_args()

    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(args.out)
    for fn in FILES:
        shutil.copy(os.path.join(SRC, fn), os.path.join(args.out, fn))
    path = os.path.join(args.out, "pystk_actor.py")
    with open(path) as f:
        code = f.read()
    code = code.replace('player_name = "CHANGE_ME"', f'player_name = "{args.player_name}"')
    code = re.sub(r'ITEM_MODE = "\w+"', f'ITEM_MODE = "{args.item_mode}"', code)
    with open(path, "w") as f:
        f.write(code)
    if args.policy:
        shutil.copy(args.policy, os.path.join(args.out, "pystk_actor.pth"))
    open(os.path.join(args.out, "__init__.py"), "w").close()

    files = sorted(os.listdir(args.out))
    size = sum(os.path.getsize(os.path.join(args.out, f)) for f in files) / 1e6
    print(f"built {args.out}: {files} ({size:.1f} MB)")
    print("upload all of them except __init__.py, plus the platform's agent.py")


if __name__ == "__main__":
    main()
