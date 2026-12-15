"""The full agent: the network drives, the rules handle the buttons.

    ctrl = Controller(checkpoint="policy.pt")
    action = ctrl.act(obs)
"""

import numpy as np

from .features import DEFAULT_FEATURES, make_features, to_canonical
from .rules import ButtonRules, HeuristicDriver


def dodge_bad_items(canon, ahead=15.0, half_width=1.6):
    # steering nudge away from the closest banana / bubble gum in our way
    best = 0.0
    for pos, kind in canon["items"]:
        x, z = float(pos[0]), float(pos[2])
        if kind in (1, 4) and 0.0 < z < ahead and abs(x) < half_width:
            push = (1.0 - z / ahead) * (-1.0 if x > 0 else 1.0)
            if abs(push) > abs(best):
                best = push
    return best


class Controller:
    def __init__(self, checkpoint=None, item_mode="attack", use_drift=None,
                 use_nitro=True, track_length=None, attack_after_steps=500, min_acc=1.0,
                 dodge=1.0, **rule_kwargs):
        self.dodge = float(dodge)  # steer away from bananas / gum ahead (0 = off)
        self.min_acc = float(min_acc)  # 1.0 = always full throttle (tested, it's better)
        self.model = None
        self.feature_config = dict(DEFAULT_FEATURES)
        self.learned_buttons = []
        if checkpoint is not None:
            import torch  # only need torch if there is a network
            from .model import load_checkpoint

            torch.set_num_threads(1)
            self.model, ckpt = load_checkpoint(checkpoint)
            self.feature_config = ckpt["feature_config"]
            self.learned_buttons = ckpt["learned_buttons"]
            extra = ckpt.get("extra", {})
            if use_drift is None:
                use_drift = extra.get("use_drift", False)
            for k in ("drift_source", "skid_start_curv", "skid_force", "skid_min_hold", "skid_max_hold",
                      "pilot_start", "pilot_release", "pilot_min_hold", "pilot_edge"):  # reuse the skid settings from training
                if k in extra and k not in rule_kwargs:
                    rule_kwargs[k] = extra[k]
        if use_drift is None:
            use_drift = True
        self.driver = HeuristicDriver()
        self.rules = ButtonRules(item_mode=item_mode, use_drift=use_drift, use_nitro=use_nitro,
                                 track_length=track_length, attack_after_steps=attack_after_steps,
                                 **rule_kwargs)
        self.reset()

    def reset(self):
        self.rules.reset()
        self.last_action = (0.0, 0.0)
        self.last_drift = 0

    def drive(self, canon):
        # what the network decides
        if self.model is None:
            self.driver.avoid_boxes = (self.rules.item_mode == "bagging"
                                       and self.rules.holding_strong(canon)
                                       and not self.rules.attack_phase(canon))
            steer, acc = self.driver(canon)
            return steer, acc, {}
        import torch
        from .model import to_game

        x = make_features(canon, self.last_action, self.feature_config, self.last_drift)
        with torch.no_grad():
            raw, *_ = self.model.act(torch.as_tensor(x).unsqueeze(0), deterministic=True)
        return to_game(raw[0].numpy(), self.learned_buttons)

    def act(self, obs):
        canon = to_canonical(obs)
        steer, acc, learned = self.drive(canon)
        if self.dodge:
            steer = float(np.clip(steer + self.dodge * dodge_bad_items(canon), -1.0, 1.0))
        acc = max(float(acc), self.min_acc)
        buttons = self.rules(canon, steer, acc, learned)
        if self.rules.steer_fix is not None:
            steer = self.rules.steer_fix
        if self.rules.acc_fix is not None:
            acc = self.rules.acc_fix
        self.last_action = (steer, 2.0 * acc - 1.0)
        self.last_drift = int(buttons["drift"])
        return {"steer": steer, "acceleration": acc, **buttons}

    def act_pystk(self, obs):
        # same thing in the numpy format of pystk2-gymnasium
        a = self.act(obs)
        return {
            "steer": np.array([a["steer"]], dtype=np.float32),
            "acceleration": np.array([a["acceleration"]], dtype=np.float32),
            **{k: int(a[k]) for k in ("brake", "drift", "fire", "nitro", "rescue")},
        }
