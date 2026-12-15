"""Reads the world record replays that come with the game.

They give the line, speed, steering and skid state of the record holder.
We use them as a "ghost" during training (--line-coef) and we also tried
to imitate them directly (didn't work).
"""
import argparse, glob, math, os
import numpy as np

ARENA = ["abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
         "gran_paradiso_island", "hacienda", "lighthouse", "olivermath", "ravenbridge_mansion",
         "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "volcano_island", "zengarden"]
DT = 0.1  # seconds per step


def replay_dir():
    # replay folder (cache location depends on the OS)
    roots = []
    try:
        from platformdirs import user_cache_dir
        roots.append(user_cache_dir("PySuperTuxKart2", "bpiwowar"))
    except ImportError:
        pass
    roots += [os.path.expanduser(r) for r in ("~/.cache/PySuperTuxKart2", "~/Library/Caches/PySuperTuxKart2")]
    for root in roots:
        c = sorted(glob.glob(os.path.join(root, "*", "data", "replay")))
        if c:
            return c[-1]
    raise FileNotFoundError(f"no STK replay folder under {roots} (run the game once to download assets)")


def load_replay(path):
    lines = open(path).read().splitlines()
    head, i = {}, 0
    while not lines[i].startswith("size:"):
        if ":" in lines[i]:
            k, v = lines[i].split(":", 1)
            head.setdefault(k.strip(), v.strip())
        i += 1
    n = int(lines[i].split()[1])
    rows = np.array([[float(x) for x in l.split()] for l in lines[i + 1:i + 1 + n]])
    return head, rows


def ghost_line(track, step=0.1):
    # record line + skid state for this track
    f = sorted(glob.glob(f"{replay_dir()}/wr_{track}_*.replay"))
    if not f:
        return None
    _, rows = load_replay(f[0])
    t = rows[:, 0]
    idx = np.unique(np.searchsorted(t, np.arange(t[0], t[-1], step)).clip(0, len(rows) - 1))
    skid = (rows[idx, 14] >= 1) & (rows[idx, 14] <= 4)
    return rows[idx, 1:4].astype(np.float32), skid


def quat_rotate_inv(q, v):
    # world vector -> kart frame
    x, y, z, w = q
    qv = np.array([-x, -y, -z])
    t = 2 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def convert(track, rows, feature_config, n_noise=0, rng=None, labels=None):
    # labels: actions to use instead of the player's (e.g. from idm.py)
    import pystk2
    from pystk2_gymnasium import AgentSpec
    from pystk2_gymnasium.envs import STKRaceEnv
    from pystk2_gymnasium.utils import rotate
    from stk_actor.features import canonical_from_pystk, make_features

    # same process, otherwise teleporting doesn't work
    env = STKRaceEnv(agent=AgentSpec(use_ai=False), use_subprocess=False, track=track,
                     num_kart=1, laps=1, max_paths=20)
    noop = {"steer": np.zeros(1, np.float32), "acceleration": np.zeros(1, np.float32),
            "brake": 0, "drift": 0, "fire": 0, "nitro": 0, "rescue": 0}
    obs, _ = env.reset(seed=0)
    for _ in range(40):  # teleport only works after "Go"
        obs, *_ = env.step(noop)
    kid = env.world.karts[0].id

    t = rows[:, 0]
    X, RAW, BTN, OFF = [], [], [], []
    last_action, last_drift, skid_time = (0.0, 1.0), 0, 0.0
    grid = labels["times"] if labels is not None else np.arange(t[0] + 0.5, t[-1] - 0.2, DT)
    for n, ts in enumerate(grid):
        i = int(min(np.searchsorted(t, ts), len(rows) - 1))
        r = rows[i]
        pos, q = r[1:4], r[4:8]
        j0, j1 = max(i - 1, 0), min(i + 1, len(rows) - 1)
        v_world = (rows[j1, 1:4] - rows[j0, 1:4]) / max(rows[j1, 0] - rows[j0, 0], 1e-3)
        if labels is not None:
            steer, acc, skid = float(labels["steer"][n]), float(labels["acc"][n]), bool(labels["skid"][n])
        else:
            steer, acc, skid = float(np.clip(r[9], -1, 1)), 1.0, 1 <= int(r[14]) <= 4
        skid_time = skid_time + DT if skid else 0.0
        poses = [(pos, q)]
        for _ in range(n_noise):  # small perturbations to get more data
            yaw = rng.normal(0, 0.08)
            dq = np.array([0, math.sin(yaw / 2), 0, math.cos(yaw / 2)])
            x, y, z, w = q
            a, b, c, d = dq
            qn = np.array([w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a,
                           w * c + x * b - y * a + z * d, w * d - x * a - y * b - z * c])
            side = quat_rotate_inv(np.array([-q[0], -q[1], -q[2], q[3]]), np.array([1.0, 0, 0]))
            poses.append((pos + side * rng.normal(0, 0.8), qn / np.linalg.norm(qn)))
        for k, (p, qq) in enumerate(poses):
            pystk2.WorldState.set_kart_location(kid, [float(v) for v in p + np.array([0, 0.3, 0])],
                                                [float(v) for v in qq], 0.0)
            obs, *_ = env.step(noop)
            canon = canonical_from_pystk(obs)
            kart = env.world.karts[0]
            canon["velocity"] = rotate(v_world, np.asarray(kart.rotation))  # same frame as velocity_lc
            canon["skeed_factor"] = min(2.5, 1.0 + 2.1 * skid_time) if skid else 1.0
            X.append(make_features(canon, last_action, feature_config, last_drift))
            RAW.append((steer, acc))
            BTN.append((0, int(skid), 0, int(r[21] > 0), 0))  # brake drift fire nitro rescue
            OFF.append(float(canon["center_path_distance"]))
        last_action, last_drift = (steer, 2.0 * acc - 1.0), int(skid)
    env.close()
    return np.array(X, np.float32), np.array(RAW, np.float32), np.array(BTN, np.int8), np.array(OFF)


def main(argv=None):
    from stk_actor.features import DEFAULT_FEATURES
    from stk_actor.model import from_game
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/demos_wr.npz")
    p.add_argument("--tracks", nargs="*", default=ARENA)
    p.add_argument("--features-off", nargs="*", default=[])
    p.add_argument("--features-on", nargs="*", default=[])
    p.add_argument("--n-paths", type=int, default=5)
    p.add_argument("--noise", type=int, default=2, help="perturbed copies per frame")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    cfg = {**DEFAULT_FEATURES, "n_paths": a.n_paths,
           **{k: False for k in a.features_off}, **{k: True for k in a.features_on}}
    rng = np.random.default_rng(a.seed)
    d = replay_dir()
    Xs, Rs, Bs = [], [], []
    for tr in a.tracks:
        f = sorted(glob.glob(f"{d}/wr_{tr}_*.replay"))
        if not f:
            print("no replay for", tr); continue
        head, rows = load_replay(f[0])
        X, R, B, off = convert(tr, rows, cfg, a.noise, rng)
        raw = np.array([from_game(s, ac) for s, ac in R], np.float32)
        Xs.append(X); Rs.append(raw); Bs.append(B)
        print(f"{tr:22s} {len(X):6d} samples  drift {B[:,1].mean():.2f}  "
              f"|center dist| median {np.median(np.abs(off)):.2f} m", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, x=np.concatenate(Xs), raw=np.concatenate(Rs),
                        buttons=np.concatenate(Bs), feature_config=np.array([str(cfg)]))
    print("saved", a.out, sum(len(x) for x in Xs), "samples")


if __name__ == "__main__":
    main()
