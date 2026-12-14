# SuperTuxKart agent

```bash
uv venv && uv pip install -r requirements.txt

# train (from the final agent)
uv run python -m training.ppo --init runs_example/best_pilot.pt --min-acc 1.0 --item-bonus 1.0 --bad-item-penalty 2.0 --use-drift --drift-source pilot --boost-bonus 0.5 --out runs/pilot

# evaluate
uv run python -m training.evaluate --agent runs_example/best_pilot.pt

# build the submission and watch a race
uv run python make_submissions.py --policy runs_example/best_pilot.pt
uv run pystk2 race --num-karts 4 --laps 1 --max-paths 20 dist/stk_actor/
```
