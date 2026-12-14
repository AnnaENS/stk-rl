"""Turns the game observation into the input vector of the network.

Two formats are accepted (pystk2-gymnasium for training, ML-Arena for the competition).
Both are first converted to the same "canonical" dict.
Kart frame: x > 0 is the side where steer > 0 turns, z points forward.
Feature groups can be switched on/off in DEFAULT_FEATURES.
"""

import math

import numpy as np

# items lying on the track (pystk2.Item.Type)
ITEM_BONUS_BOX, ITEM_BANANA, ITEM_NITRO_BIG, ITEM_NITRO_SMALL, ITEM_BUBBLEGUM = 0, 1, 2, 3, 4
ITEM_EASTER_EGG = 6
# items you can hold (pystk2.Powerup.Type)
PU_NOTHING, PU_BUBBLEGUM, PU_CAKE, PU_BOWLING, PU_ZIPPER, PU_PLUNGER = 0, 1, 2, 3, 4, 5
PU_SWITCH, PU_SWATTER, PU_RUBBERBALL, PU_PARACHUTE, PU_ANVIL = 6, 7, 8, 9, 10
N_POWERUPS = 11
# attachments (pystk2.Attachment.Type, NOTHING = 9)
ATTACHMENT_VALUES = [9, 0, 1, 2, 3, 6]  # nothing, parachute, anvil, bomb, swatter, gum shield

DEFAULT_FEATURES = {
    # feature groups, switch them on/off here
    "speed": True,  # forward / lateral / total speed
    "steer_limit": True,  # max steering angle
    "center": True,  # distance to the track center
    "paths": True,  # next track segments
    "karts": True,  # closest opponents
    "items": True,  # closest items
    "powerup": True,  # held item + count + nitro
    "attachment": True,  # attachment
    "last_action": True,  # previous action
    "misc": False,  # skid factor, jumping, shield
    "last_drift": False,  # were we drifting at the previous step
    "n_paths": 5,  # segments seen ahead (20 on the platform)
}
N_PATHS = 5
N_KARTS = 3
N_ITEMS = 5


def _vec(x, n=3, default=0.0):
    if x is None:
        return np.full(n, default, dtype=np.float32)
    return np.asarray(x, dtype=np.float32).reshape(-1)[:n]


def _scal(x, default=0.0):
    if x is None:
        return float(default)
    return float(np.asarray(x, dtype=np.float32).reshape(-1)[0])


def canonical_from_pystk(obs):
    # pystk2-gymnasium format -> canonical dict
    starts = obs.get("paths_start", ()) or ()
    ends = obs.get("paths_end", ()) or ()
    widths = obs.get("paths_width", ()) or ()
    paths = [
        (_vec(s), _vec(e), _scal(w, 8.0)) for s, e, w in zip(starts, ends, widths)
    ]
    items = [
        (_vec(p), int(t))
        for p, t in zip(obs.get("items_position", ()) or (), obs.get("items_type", ()) or ())
    ]
    return {
        "velocity": _vec(obs.get("velocity")),
        "center_path": _vec(obs.get("center_path")),
        "center_path_distance": _scal(obs.get("center_path_distance")),
        "max_steer_angle": _scal(obs.get("max_steer_angle"), 0.5),
        "energy": _scal(obs.get("energy")),
        "powerup": int(_scal(obs.get("powerup_type"), 0)),
        "powerup_count": int(_scal(obs.get("powerup_count"), 0)),
        "attachment": int(_scal(obs.get("attachment"), 9)),
        "distance_down_track": _scal(obs.get("distance_down_track")),
        "skeed_factor": _scal(obs.get("skeed_factor"), 1.0),
        "jumping": _scal(obs.get("jumping"), 0.0),
        "shield_time": _scal(obs.get("shield_time"), 0.0),
        "phase": int(_scal(obs.get("phase"), 3)),
        "paths": paths,
        "karts": [_vec(k) for k in (obs.get("karts_position", ()) or ())],
        "items": items,
    }


def canonical_from_mlarena(obs):
    # ML-Arena format -> canonical dict (defaults for missing keys)
    paths = []
    for p in obs.get("paths") or []:
        paths.append((_vec(p.get("start")), _vec(p.get("end")), _scal(p.get("width"), 8.0)))
    items = []
    for it in obs.get("items") or []:
        if isinstance(it, dict):
            items.append((_vec(it.get("pos")), int(it.get("type", 0))))
    powerup = obs.get("powerup", obs.get("powerup_type", 0))
    return {
        "velocity": _vec(obs.get("velocity")),
        "center_path": _vec(obs.get("center_path")),
        "center_path_distance": _scal(obs.get("center_path_distance")),
        "max_steer_angle": _scal(obs.get("max_steer_angle"), 0.5),
        "energy": _scal(obs.get("energy")),
        "powerup": int(_scal(powerup, 0)),
        "powerup_count": int(_scal(obs.get("powerup_count"), 1 if powerup else 0)),
        "attachment": int(_scal(obs.get("attachment"), 9)),
        "distance_down_track": _scal(obs.get("distance_down_track")),
        "skeed_factor": _scal(obs.get("skeed_factor"), 1.0),
        "jumping": _scal(obs.get("jumping"), 0.0),
        "shield_time": _scal(obs.get("shield_time"), 0.0),
        "phase": int(_scal(obs.get("phase"), 3)),
        "paths": paths,
        "karts": [_vec(k) for k in (obs.get("karts") or [])],
        "items": items,
    }


def to_canonical(obs):
    # figure out which format we got
    if "paths" in obs or "karts" in obs or "items" in obs:
        return canonical_from_mlarena(obs)
    return canonical_from_pystk(obs)


def _polar(v, scale):
    # point -> (normalized angle, normalized distance)
    return math.atan2(float(v[0]), float(v[2])) / math.pi, min(math.hypot(float(v[0]), float(v[2])) / scale, 1.0)


def feature_size(config=None):
    config = {**DEFAULT_FEATURES, **(config or {})}
    sizes = {
        "speed": 3,
        "steer_limit": 1,
        "center": 2,
        "paths": int(config["n_paths"]) * 6,
        "karts": N_KARTS * 3,
        "items": N_ITEMS * 6,
        "powerup": N_POWERUPS + 2,
        "attachment": len(ATTACHMENT_VALUES),
        "last_action": 2,
        "misc": 3,
        "last_drift": 1,
    }
    return sum(sizes[k] for k, on in config.items() if k in sizes and on)


def make_features(canon, last_action=(0.0, 0.0), config=None, last_drift=0):
    # canonical dict -> vector (values roughly in [-1, 1])
    config = {**DEFAULT_FEATURES, **(config or {})}
    f = []

    if config["speed"]:
        v = canon["velocity"]
        f += [np.clip(v[2] / 30.0, -1, 1.5), np.clip(v[0] / 10.0, -1, 1), min(np.linalg.norm(v) / 30.0, 1.5)]

    if config["steer_limit"]:
        f.append(canon["max_steer_angle"])

    if config["center"]:
        half_w = canon["paths"][0][2] / 2.0 if canon["paths"] else 4.0
        f += [
            float(np.clip(canon["center_path_distance"] / max(half_w, 1.0), -3, 3)),
            float(np.clip(canon["center_path_distance"] / 10.0, -1, 1)),
        ]

    if config["paths"]:
        for i in range(int(config["n_paths"])):
            if i < len(canon["paths"]):
                s, e, w = canon["paths"][i]
                a_s, d_s = _polar(s, 60.0)
                a_e, d_e = _polar(e, 60.0)
                f += [a_s, d_s, a_e, d_e, min(w / 20.0, 1.5), 1.0]
            else:
                f += [0.0] * 6

    if config["karts"]:
        for i in range(N_KARTS):
            if i < len(canon["karts"]):
                k = canon["karts"][i]
                f += [float(np.clip(k[0] / 20.0, -1, 1)), float(np.clip(k[2] / 30.0, -1, 1)), 1.0]
            else:
                f += [0.0] * 3

    if config["items"]:
        ahead = [(p, t) for p, t in canon["items"] if p[2] > -2.0]
        for i in range(N_ITEMS):
            if i < len(ahead):
                p, t = ahead[i]
                box = 1.0 if t == ITEM_BONUS_BOX else 0.0
                nitro = 1.0 if t in (ITEM_NITRO_BIG, ITEM_NITRO_SMALL) else 0.0
                bad = 1.0 if t in (ITEM_BANANA, ITEM_BUBBLEGUM) else 0.0
                f += [float(np.clip(p[0] / 10.0, -1, 1)), float(np.clip(p[2] / 30.0, -1, 1)), box, nitro, bad, 1.0]
            else:
                f += [0.0] * 6

    if config["powerup"]:
        onehot = [0.0] * N_POWERUPS
        if 0 <= canon["powerup"] < N_POWERUPS:
            onehot[canon["powerup"]] = 1.0
        f += onehot + [min(canon["powerup_count"] / 3.0, 1.0), min(canon["energy"] / 3.0, 1.5)]

    if config["attachment"]:
        f += [1.0 if canon["attachment"] == v else 0.0 for v in ATTACHMENT_VALUES]

    if config["last_action"]:
        f += [float(last_action[0]), float(last_action[1])]

    if config["misc"]:
        f += [canon["skeed_factor"] - 1.0, canon["jumping"], min(canon["shield_time"] / 10.0, 1.0)]

    if config["last_drift"]:
        f.append(float(last_drift))

    out = np.asarray(f, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
