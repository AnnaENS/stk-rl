"""Entry point for ML-Arena / pystk2 race.

get_actor(...) is called once, then actor(state, obs) at every step.
If pystk_actor.pth is here, the network drives.
"""

import logging
from pathlib import Path

import numpy as np

from .policy import Controller

logger = logging.getLogger(__name__)

# env name (no wrapper, we compute the features ourselves)
env_name = "supertuxkart/full-v0"
# name shown in the race
player_name = "CHANGE_ME"
# item strategy: "none", "asap", "attack" or "bagging"
ITEM_MODE = "attack"
MIN_ACC = 1.0  # always full throttle, about 0.2 places better on average
# network weights
WEIGHTS = "pystk_actor.pth"


def _safe_action():
    # fallback action if something goes wrong
    return {"acceleration": np.array([1.0], dtype=np.float32), "steer": np.array([0.0], dtype=np.float32),
            "brake": 0, "drift": 0, "fire": 0, "nitro": 0, "rescue": 0}


def get_actor(module_dir, observation_space, action_space):
    weights = Path(module_dir) / WEIGHTS
    ctrl = Controller(checkpoint=str(weights) if weights.exists() else None, item_mode=ITEM_MODE, min_acc=MIN_ACC)
    ctrl.reset()
    errors = {"count": 0}

    def actor(state, obs):
        # an exception means 0 points on ML-Arena, so catch everything
        try:
            return ctrl.act_pystk(obs)
        except Exception as exc:
            errors["count"] += 1
            if errors["count"] <= 3:
                logger.warning("actor error, safe action used: %r", exc)
            return _safe_action()

    return actor
