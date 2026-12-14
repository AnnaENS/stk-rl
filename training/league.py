"""Opponents for league training: STK bots, the heuristic driver or older versions of the agent."""

import glob
import os

from stk_actor.policy import Controller

ITEM_MODES = ("attack", "asap", "bagging")


def list_pool(pool_dir):
    if not pool_dir or not os.path.isdir(pool_dir):
        return []
    return sorted(glob.glob(os.path.join(pool_dir, "*.pt")))


def sample_opponents(rng, n, pool, p_bot=0.3, p_heuristic=0.1):
    # pick n opponents
    specs = []
    for _ in range(n):
        u = rng.random()
        if u < p_bot or (not pool and u >= p_bot + p_heuristic):
            specs.append("bot")
        elif u < p_bot + p_heuristic:
            specs.append("heuristic")
        else:
            specs.append(pool[int(rng.integers(len(pool)))])
    return specs


class OpponentCache:
    # keep the opponents loaded

    def __init__(self):
        self.cache = {}

    def get(self, spec, slot, item_mode="attack"):
        key = (spec, slot)
        if key not in self.cache:
            try:
                self.cache[key] = Controller(checkpoint=None if spec == "heuristic" else spec,
                                             item_mode=item_mode)
            except Exception:  # file not ready yet, use the heuristic
                return self.get("heuristic", slot, item_mode)
        ctrl = self.cache[key]
        ctrl.rules.item_mode = item_mode
        ctrl.reset()
        return ctrl
