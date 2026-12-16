"""Hand written parts of the agent (not learned).

- HeuristicDriver: simple driver that aims at a point ahead.
- SkidPilot: handles the skids (see below).
- ButtonRules: the buttons (rescue, fire, nitro, drift) and the item strategy
  ("none", "asap", "attack", "bagging").
The same rules are used for training and in the race.
"""

import math

import numpy as np

from .features import (
    ITEM_BANANA, ITEM_BONUS_BOX, ITEM_BUBBLEGUM, PU_ANVIL, PU_BOWLING, PU_BUBBLEGUM,
    PU_CAKE, PU_NOTHING, PU_PARACHUTE, PU_PLUNGER, PU_RUBBERBALL, PU_SWATTER,
    PU_SWITCH, PU_ZIPPER,
)

ITEM_MODES = ("none", "asap", "attack", "bagging")
STRONG_POWERUPS = {PU_ZIPPER, PU_RUBBERBALL, PU_PARACHUTE, PU_CAKE, PU_ANVIL}


def speed_of(canon):
    return float(np.linalg.norm(canon["velocity"]))


def angle_to(p):
    # angle to a point, in the kart frame
    return math.atan2(float(p[0]), max(float(p[2]), 1e-3))


def lookahead_point(canon, distance):
    # first track point at least `distance` meters away
    if not canon["paths"]:
        cp = canon["center_path"]
        return np.array([cp[0], 0.0, max(cp[2], 1.0)], dtype=np.float32)
    for _, end, _ in canon["paths"]:
        if end[2] > 0 and math.hypot(end[0], end[2]) >= distance:
            return end
    return canon["paths"][-1][1]


def track_curvature(canon, far=35.0):
    # big angle = sharp turn coming
    return angle_to(lookahead_point(canon, far))


def race_fraction(canon, step, track_length=None, attack_after_steps=500):
    # rough race progress, used by bagging
    if track_length:
        return float(np.clip(canon["distance_down_track"] / track_length, 0.0, 1.0))
    return min(step / max(attack_after_steps, 1), 1.0)


class SkidPilot:
    """Skid pilot.

    What we measured in the game: when you skid to one side, the kart ALWAYS turns
    to that side. The steering only changes how much it turns
    (yaw rate ~ d * (0.78 + 0.44*u*d) rad/s, so between 0.34 and 1.22).
    Releasing the skid after ~1 s gives a boost.

    The pilot aims at a point ahead (pure pursuit), starts a skid if the turn is
    sharp and long enough, sets the steering with the formula above and releases
    when the turn is over (after min_hold steps to get the boost).
    """

    def __init__(self, start_rate=0.5, release_rate=0.3, min_hold=12, max_hold=60,
                 look=12.0, look_per_speed=0.6, min_speed=15.0, edge=0.6,
                 far_scale=2.0, far_frac=0.5, off_start=0.5):
        self.edge = edge  # stop if we get too close to the edge
        # start check: the turn must go on at a point far_scale x further (at least far_frac x start_rate),
        # and we must be near the middle (|offset| < off_start * edge * half width)
        self.far_scale, self.far_frac, self.off_start = far_scale, far_frac, off_start
        self.start_rate, self.release_rate = start_rate, release_rate
        self.min_hold, self.max_hold = min_hold, max_hold
        self.look, self.look_per_speed, self.min_speed = look, look_per_speed, min_speed
        self.reset()

    def reset(self):
        self.side, self.t = 0.0, 0

    def desired_rate(self, canon, scale=1.0):
        v = speed_of(canon)
        p = lookahead_point(canon, scale * (self.look + self.look_per_speed * v))
        a = angle_to(p)
        dist = max(math.hypot(float(p[0]), float(p[2])), 1.0)
        return 2.0 * v * math.sin(a) / dist

    def __call__(self, canon, steer, allowed=True):
        # returns (drift button, steering); allowed = the network wants to skid here
        v = speed_of(canon)
        w = self.desired_rate(canon)
        half = 0.5 * float(canon["paths"][0][2]) if canon["paths"] else 5.0  # half track width
        off = abs(float(canon["center_path_distance"]))
        if self.side == 0.0:
            w_far = self.desired_rate(canon, self.far_scale)  # the turn has to go on further ahead too
            if (allowed and v > self.min_speed and abs(w) > self.start_rate and w * w_far > 0
                    and abs(w_far) > self.far_frac * self.start_rate and off < self.off_start * self.edge * half):
                self.side, self.t = (1.0 if w > 0 else -1.0), 1
                return 1, self.side  # full lock at the start so we skid on the right side
            return 0, steer
        self.t += 1
        wd = w * self.side
        if (v < 8.0 or self.t > self.max_hold or wd < -0.2 or off > self.edge * half
                or (wd < self.release_rate and self.t >= self.min_hold)):
            self.side, self.t = 0.0, 0
            return 0, steer
        u = float(np.clip((wd - 0.78) / 0.44, -1.0, 1.0))
        return 1, self.side * u


class HeuristicDriver:
    # aim at a point ahead, avoid bananas

    def __init__(self, gain=2.5, avoid_items=True, avoid_boxes=False):
        self.gain = gain
        self.avoid_items = avoid_items
        self.avoid_boxes = avoid_boxes  # used by bagging

    def __call__(self, canon):
        speed = speed_of(canon)
        target = np.array(lookahead_point(canon, 8.0 + 0.8 * speed), dtype=np.float32)

        # shift the target to dodge bananas / gum
        if self.avoid_items:
            for pos, t in canon["items"]:
                bad = t in (ITEM_BANANA, ITEM_BUBBLEGUM) or (self.avoid_boxes and t == ITEM_BONUS_BOX)
                if bad and 0.0 < pos[2] < 20.0 and abs(pos[0]) < 2.0:
                    target[0] += -3.0 if pos[0] >= 0 else 3.0
                    break

        angle = angle_to(target)
        steer = float(np.clip(self.gain * angle, -1.0, 1.0))
        sharp = abs(track_curvature(canon)) > 0.6
        acceleration = 0.7 if (sharp and speed > 20.0) else 1.0
        return steer, acceleration


class ButtonRules:
    # button rules, call reset() before each race

    def __init__(self, item_mode="attack", use_drift=True, use_nitro=True,
                 track_length=None, attack_after_steps=500, hold_timeout=200,
                 skid_start_curv=0.4, skid_min_hold=12, skid_max_hold=35, skid_release_curv=0.15,
                 drift_source="policy", skid_force=False, pilot_start=0.5, pilot_release=0.3,
                 pilot_min_hold=12, pilot_edge=0.6, unstick=True, pilot_residual=0.0,
                 pilot_max_hold=60, pilot_look=12.0, pilot_look_per_speed=0.6, pilot_min_speed=15.0,
                 pilot_far_scale=2.0, pilot_far_frac=0.5, pilot_off_start=0.5):
        if item_mode not in ITEM_MODES:
            raise ValueError(f"unknown item mode {item_mode}")
        # skid boost: ~1 s gives yellow, ~3 s gives red
        self.skid_start_curv = skid_start_curv
        self.drift_source = drift_source  # who decides to skid: "policy", "rule" or "pilot"
        # skid_force: force skids in sharp turns (experiment)
        self.skid_force, self.skid_dir, self.steer_fix = skid_force, 1.0, None
        # pilot mode: SkidPilot does the skid
        # unstick: when blocked against a wall, back up while turning instead of waiting for rescue
        self.unstick, self.acc_fix = unstick, None
        # pilot_residual: during a pilot skid, the network's steering is added to the pilot's
        # steering with this weight (0 = the pilot steers alone, as before)
        self.pilot_residual = float(pilot_residual)
        self.pilot = SkidPilot(start_rate=pilot_start, release_rate=pilot_release, min_hold=int(pilot_min_hold),
                               edge=pilot_edge, max_hold=int(pilot_max_hold), look=pilot_look,
                               look_per_speed=pilot_look_per_speed, min_speed=pilot_min_speed,
                               far_scale=pilot_far_scale, far_frac=pilot_far_frac, off_start=pilot_off_start)
        self.skid_min_hold = skid_min_hold
        self.skid_max_hold = skid_max_hold
        self.skid_release_curv = skid_release_curv
        self.item_mode = item_mode
        self.use_drift = use_drift
        self.use_nitro = use_nitro
        self.track_length = track_length
        self.attack_after_steps = attack_after_steps
        self.hold_timeout = hold_timeout
        self.reset()

    def reset(self):
        self.step = 0
        self.slow_steps = 0
        self.rescue_cooldown = 0
        self.hold_steps = 0
        self.last_powerup = PU_NOTHING
        self.skid_steps = 0
        self.blocked, self.reverse_steps, self.reverse_dir, self.tries = 0, 0, 1.0, 0
        if hasattr(self, "pilot"):
            self.pilot.reset()

    def attack_phase(self, canon):
        frac = race_fraction(canon, self.step, self.track_length, self.attack_after_steps)
        return frac >= 0.6

    def holding_strong(self, canon):
        return canon["powerup"] in STRONG_POWERUPS or canon["powerup_count"] > 1

    def unstick_step(self, canon, acceleration):
        # returns (steer, acc, brake) to use, or None to drive normally
        if not self.unstick or self.step < 50:
            return None
        if self.reverse_steps > 0:
            self.reverse_steps -= 1
            return self.reverse_dir, 0.0, 1
        if acceleration > 0.3 and speed_of(canon) < 2.0:
            self.blocked += 1
        else:
            self.blocked, self.tries = 0, 0 if speed_of(canon) > 8.0 else self.tries
        if self.blocked >= 5 and self.tries < 3:
            self.blocked, self.tries, self.reverse_steps = 0, self.tries + 1, 8
            a = angle_to(lookahead_point(canon, 10.0))
            self.reverse_dir = -1.0 if a > 0 else 1.0  # backing up: turn the other way to face the track
            return self.reverse_dir, 0.0, 1
        return None

    def rescue(self, canon, acceleration):
        # rescue if we are stuck for ~2.5 s
        if self.rescue_cooldown > 0:
            self.rescue_cooldown -= 1
            return 0
        if self.step > 50 and acceleration > 0.3 and speed_of(canon) < 1.0:
            self.slow_steps += 1
        else:
            self.slow_steps = 0
        if self.slow_steps >= 25:
            self.slow_steps = 0
            self.rescue_cooldown = 40
            return 1
        return 0

    def fire(self, canon):
        pu = canon["powerup"]
        if pu != self.last_powerup:
            self.hold_steps = 0
            self.last_powerup = pu
        if pu == PU_NOTHING:
            return 0
        self.hold_steps += 1
        mode = self.item_mode
        if mode == "none":
            return 0
        if mode == "asap":
            return 1

        karts = canon["karts"]
        ahead = [k for k in karts if k[2] > 1.0]
        behind = [k for k in karts if k[2] <= 1.0]
        near_ahead = min(ahead, key=lambda k: k[2], default=None)
        threatened = any(math.hypot(k[0], k[2]) < 12.0 for k in behind)

        # bagging: keep the good items for the end
        if mode == "bagging" and not self.attack_phase(canon):
            if pu == PU_BUBBLEGUM:
                return 1 if threatened else 0
            if self.holding_strong(canon):
                return 0

        if self.hold_steps > self.hold_timeout:
            return 1
        if pu == PU_BOWLING:
            return 1 if near_ahead is not None and near_ahead[2] < 35 and abs(angle_to(near_ahead)) < 0.15 else 0
        if pu in (PU_CAKE, PU_PLUNGER):
            return 1 if near_ahead is not None and near_ahead[2] < 45 else 0
        if pu == PU_SWATTER:
            return 1 if any(math.hypot(k[0], k[2]) < 8.0 for k in karts) else 0
        if pu in (PU_RUBBERBALL, PU_PARACHUTE, PU_ANVIL):
            return 1 if ahead else 0
        if pu == PU_ZIPPER:
            return 1 if abs(track_curvature(canon)) < 0.2 else 0
        if pu == PU_BUBBLEGUM:
            return 1 if threatened else 0
        if pu == PU_SWITCH:
            return 1
        return 1

    def nitro(self, canon):
        if not self.use_nitro or canon["energy"] <= 0.0:
            return 0
        if self.item_mode == "bagging" and not self.attack_phase(canon):
            return 0
        return 1 if abs(track_curvature(canon)) < 0.15 and speed_of(canon) > 10.0 else 0

    def drift(self, canon, steer, wanted=None):
        # old drift logic (before SkidPilot)
        if self.skid_steps > 0:  # currently skidding
            self.skid_steps += 1
            if speed_of(canon) < 5.0 or self.skid_steps > self.skid_max_hold:
                self.skid_steps = 0
                return 0
            if self.skid_steps <= self.skid_min_hold:
                return 1  # hold it long enough to get the boost
            keep = wanted if wanted is not None else abs(track_curvature(canon)) > self.skid_release_curv
            if not keep:
                self.skid_steps = 0
                return 0
            return 1
        curv = track_curvature(canon)
        start = wanted if wanted is not None else (
            self.use_drift and abs(curv) > self.skid_start_curv
            and (self.skid_force or abs(steer) > 0.3) and speed_of(canon) > 15.0)
        if start:
            self.skid_dir = 1.0 if curv > 0 else -1.0
            self.skid_steps = 1
            return 1
        return 0

    def __call__(self, canon, steer, acceleration, learned=None):
        # compute all buttons
        self.step += 1
        buttons = {
            "brake": 0,
            "rescue": self.rescue(canon, acceleration),
            "fire": self.fire(canon),
            "nitro": self.nitro(canon),
        }
        learned = dict(learned or {})
        wanted = bool(learned.pop("drift")) if "drift" in learned else None
        if self.drift_source == "rule":
            wanted = None
        self.steer_fix, self.acc_fix = None, None
        fix = self.unstick_step(canon, acceleration)
        if fix is not None:
            self.steer_fix, self.acc_fix, buttons["brake"] = fix
            buttons["drift"] = 0
            buttons.update({k: int(v) for k, v in learned.items() if k != "drift"})
            return buttons
        if self.drift_source == "pilot":
            if self.use_drift:
                buttons["drift"], fixed = self.pilot(canon, steer, True if wanted is None else wanted)
                if buttons["drift"]:
                    self.steer_fix = float(np.clip(fixed + self.pilot_residual * steer, -1.0, 1.0))
            else:
                buttons["drift"] = 0
            buttons.update({k: int(v) for k, v in learned.items()})
            return buttons
        buttons["drift"] = self.drift(canon, steer, wanted)
        if self.skid_force and buttons["drift"] and self.skid_steps in (1, 2):
            self.steer_fix = self.skid_dir * max(abs(steer), 0.35)
        buttons.update({k: int(v) for k, v in learned.items()})
        return buttons
