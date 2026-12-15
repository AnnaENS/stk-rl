"""Training env (gymnasium) on top of pystk2-gymnasium.

- observations = the same features as in the race
- starts: teleported anywhere on the track (300 step chunks), sometimes with
  the bots around us; or a full race; or a league race
- progress computed ourselves (distance_down_track stays at 0 after a teleport)
- reward = progress - time - off road (+ places gained, items, bananas, boosts...)
"""

import math

import gymnasium as gym
import numpy as np
import pystk2
from gymnasium import spaces
from pystk2_gymnasium import AgentSpec
from pystk2_gymnasium.envs import STKRaceEnv, STKRaceMultiEnv

from stk_actor.features import DEFAULT_FEATURES, canonical_from_pystk, feature_size, make_features
from stk_actor.model import from_game, to_game
from stk_actor.rules import ButtonRules

from .league import ITEM_MODES, OpponentCache, list_pool, sample_opponents

# tracks ML-Arena doesn't use
EXCLUDED_TRACKS = {"minigolf", "mines", "stk_enterprise", "xr591"}
ARENA_TRACKS = [
    "abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
    "gran_paradiso_island", "hacienda", "lighthouse", "olivermath", "ravenbridge_mansion",
    "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "volcano_island", "zengarden",
]
# same as ML-Arena (and ~4x faster)
MAX_PATHS = 20
# race ends 600 steps after the first finisher
AFTER_FIRST_FINISH = 600

NOOP = {
    "acceleration": np.array([0.0], dtype=np.float32), "steer": np.array([0.0], dtype=np.float32),
    "brake": 0, "drift": 0, "fire": 0, "nitro": 0, "rescue": 0,
}


class TrainEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, tracks=None, num_kart=4, difficulty=2, random_start_prob=0.7,
                 chunk_steps=300, full_race_steps=3000, item_mode="attack", use_drift=False,
                 learned_buttons=(), feature_config=None, use_ai=False,
                 league_prob=0.0, pool_dir=None, opp_bot=0.3, opp_heuristic=0.1,
                 spread_prob=0.5, spread_m=40.0,
                 progress_scale=0.1, time_penalty=0.01, offroad_penalty=0.05,
                 overtake_bonus=1.0, finish_bonus=10.0, boost_bonus=0.0,
                 line_coef=0.0, skid_match=0.0, min_acc=0.0, item_bonus=0.0, boost_offroad_free=False, rule_kwargs=None,
                 bad_item_penalty=0.0, gap_coef=0.0):
        super().__init__()
        self.gap_coef, self.last_gap = float(gap_coef), None
        self.bad_item_penalty, self.bad_cooldown = float(bad_item_penalty), 0
        self.boost_offroad_free = boost_offroad_free
        self.min_acc, self.item_bonus = float(min_acc), float(item_bonus)
        self.line_coef, self.skid_match = line_coef, skid_match
        self.wr_lines = {}  # world record ghosts, loaded when needed
        self.boost_bonus = boost_bonus
        self.v_plain = {}  # normal top speed, to detect boosts
        self.feature_config = {**DEFAULT_FEATURES, **(feature_config or {})}
        self.learned_buttons = list(learned_buttons)
        self.random_start_prob = random_start_prob
        self.chunk_steps = chunk_steps
        self.full_race_steps = full_race_steps
        self.use_ai = use_ai
        self.num_kart = num_kart
        self.league_prob = league_prob
        self.spread_prob = spread_prob
        self.spread_m = spread_m
        self.pool_dir = pool_dir
        self.opp_bot, self.opp_heuristic = opp_bot, opp_heuristic
        self.progress_scale = progress_scale
        self.time_penalty = time_penalty
        self.offroad_penalty = offroad_penalty
        self.overtake_bonus = overtake_bonus
        self.finish_bonus = finish_bonus

        self.single = STKRaceEnv(agent=AgentSpec(use_ai=use_ai), use_subprocess=False,
                                 num_kart=num_kart, difficulty=difficulty, max_paths=MAX_PATHS)
        self.multi = None
        if league_prob > 0 and not use_ai:
            self.multi = STKRaceMultiEnv(agents=[AgentSpec(name=f"k{i}") for i in range(num_kart)],
                                         use_subprocess=False, num_kart=num_kart,
                                         difficulty=difficulty, max_paths=MAX_PATHS)
            self.opponent_cache = OpponentCache()
        self.env, self.mode = self.single, "grid"
        self.tracks = list(tracks) if tracks else list(ARENA_TRACKS)
        self.rules = ButtonRules(item_mode=item_mode, use_drift=use_drift, **(rule_kwargs or {}))

        n = feature_size(self.feature_config)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.action_space = spaces.Box(-np.inf, np.inf, (2 + len(self.learned_buttons),), np.float32)

    @property
    def kart_ix(self):
        return self.env.kart_indices[0] if self.mode == "league" else self.env.kart_ix

    @property
    def kart(self):
        return self.env.world.karts[self.kart_ix]

    def _progress(self, k=None):
        # distance along the track
        track, k = self.env.track, (k if k is not None else self.kart)
        n = k.node
        s, e = np.asarray(track.path_nodes[n][0]), np.asarray(track.path_nodes[n][1])
        d = e - s
        length = float(np.linalg.norm(d)) + 1e-6
        along = float(np.clip(np.dot(np.asarray(k.location) - s, d) / length, 0.0, length))
        return float(track.path_distance[n][0]) + along

    def _place(self, kart, node, lateral):
        # teleport a kart onto a track node
        track = self.env.track
        s, e = np.asarray(track.path_nodes[node][0]), np.asarray(track.path_nodes[node][1])
        d = e - s
        yaw = math.atan2(d[0], d[2])
        side = np.array([d[2], 0.0, -d[0]]) / (math.hypot(d[0], d[2]) + 1e-6)
        width = float(np.asarray(track.path_width[node]).reshape(-1)[0])
        pos = s + side * lateral * width / 2 + np.array([0.0, 0.5, 0.0])
        q = [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]
        pystk2.WorldState.set_kart_location(kart.id, [float(v) for v in pos], q, 0.0)

    def _teleport(self, rng):
        n_nodes = len(self.env.track.path_nodes)
        node = int(rng.integers(n_nodes))
        self._place(self.kart, node, rng.uniform(-0.3, 0.3))
        self.spread = rng.random() < self.spread_prob
        if self.spread:  # other karts 5 to 40 m ahead or behind
            track = self.env.track
            length = track.length
            starts = np.asarray(track.path_distance)[:, 0]
            others = [k for i, k in enumerate(self.env.world.karts) if i != self.kart_ix]
            used = {node}
            for k in others:
                off = rng.uniform(5.0, self.spread_m) * (1 if rng.random() < 0.5 else -1)
                target = (starts[node] + off) % length
                gap = np.abs((starts - target + length / 2) % length - length / 2)
                for cand in np.argsort(gap):  # closest free node
                    if int(cand) not in used:
                        used.add(int(cand))
                        self._place(k, int(cand), rng.uniform(-0.5, 0.5))
                        break
        return self._raw_step(NOOP)

    def _relative_rank(self):
        # our rank, computed ourselves
        length = self.env.track.length
        me = self._progress()
        ahead = 0
        for i, k in enumerate(self.env.world.karts):
            if i != self.kart_ix:
                d = (self._progress(k) - me + length / 2) % length - length / 2
                ahead += d > 0
        return 1 + ahead

    def _gap(self):
        # metres ahead of the best other kart (negative = behind the leader)
        if len(self.env.world.karts) < 2:
            return None
        length = self.env.track.length
        me = self._progress()
        best = max((self._progress(k) - me + length / 2) % length - length / 2
                   for i, k in enumerate(self.env.world.karts) if i != self.kart_ix)
        return -best

    def _obs(self, raw_obs):
        self.canon = canonical_from_pystk(raw_obs)
        return make_features(self.canon, self.last_action, self.feature_config, self.last_drift)

    def _raw_step(self, action):
        # one game step
        if self.mode != "league":
            obs, _, terminated, _, info = self.env.step(action)
            return obs, terminated, int(info["position"])
        actions = {"0": action}
        for i, ctrl in enumerate(self.opponents, start=1):
            actions[str(i)] = ctrl.act_pystk(self.league_obs[str(i)])
        obs, _, _, _, info = self.env.step(actions)
        self.league_obs = obs
        return obs["0"], bool(info["terminated"]["0"]), int(info["infos"]["0"]["position"])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        track = self.tracks[int(rng.integers(len(self.tracks)))]

        if self.multi is not None and rng.random() < self.league_prob:
            mode, target = "league", self.multi
        else:
            mode = "chunk" if rng.random() < self.random_start_prob else "grid"
            target = self.single
        if target is not self.env and getattr(self.env._stk, "race", None) is not None:
            self.env._stk.close()  # only one STK race per process
        self.env, self.mode = target, mode
        self.env.default_track = track
        self.track_name = track

        if mode == "league":
            specs = sample_opponents(rng, self.num_kart - 1, list_pool(self.pool_dir),
                                     self.opp_bot, self.opp_heuristic)
            controlled = [s for s in specs if s != "bot"]  # the other karts are bots
            self.multi.agents = [AgentSpec(name="learner")] + [AgentSpec(name=f"opp{i}") for i in range(len(controlled))]
            self.opponents = [self.opponent_cache.get(s, i, ITEM_MODES[int(rng.integers(len(ITEM_MODES)))])
                              for i, s in enumerate(controlled)]
            obs, _ = self.env.reset(seed=int(rng.integers(2**31)))
            self.league_obs = obs
            obs = obs["0"]
        else:
            self.opponents = []
            obs, _ = self.env.reset(seed=int(rng.integers(2**31)))

        for _ in range(100):  # wait for "Go"
            if int(obs["phase"]) >= 3:
                break
            obs, _, _ = self._raw_step(NOOP)

        self.spread = False
        if mode == "chunk":
            obs, _, _ = self._teleport(rng)
        self.limit = self.chunk_steps if mode == "chunk" else self.full_race_steps

        self.rules.reset()
        self.rules.track_length = None if mode == "chunk" else self.env.track.length
        self.steps = 0
        self.first_finish = None
        self.total_progress = 0.0
        self.last_progress = self._progress()
        self.laps_unwrapped = 0
        self.frontier = self.last_progress
        self.position = int(self.kart.position)
        self.rel_rank = self._relative_rank() if self.spread else None
        self.last_gap = self._gap() if self.gap_coef else None
        self.last_action = (0.0, 0.0)
        self.last_drift = 0
        self.drift_len = 0
        self.since_release = None
        self.boost_paid = True
        return self._obs(obs), {"track": track, "mode": mode}

    def step(self, raw_action):
        steer, acc, learned = to_game(np.asarray(raw_action, dtype=np.float32), self.learned_buttons)
        acc = max(float(acc), self.min_acc)  # full throttle like in the race
        had_item = self.canon["powerup"] != 0
        energy_before = float(self.canon["energy"])
        buttons = self.rules(self.canon, steer, acc, learned)
        if self.rules.steer_fix is not None:
            steer = self.rules.steer_fix
        if self.rules.acc_fix is not None:
            acc = self.rules.acc_fix
        action = {"steer": np.array([steer], np.float32),
                  "acceleration": np.array([acc], np.float32), **buttons}
        obs, terminated, position = self._raw_step(action)
        self.steps += 1

        expert = None
        if self.use_ai:  # the bot is driving (for BC)
            a = obs["action"]  # computed from the previous obs
            expert = {"raw": from_game(float(np.asarray(a["steer"]).reshape(-1)[0]),
                                       float(np.asarray(a["acceleration"]).reshape(-1)[0])),
                      **{b: int(a[b]) for b in ("brake", "drift", "fire", "nitro", "rescue")}}
            steer = float(np.asarray(a["steer"]).reshape(-1)[0])
            acc = float(np.asarray(a["acceleration"]).reshape(-1)[0])
            buttons = {**buttons, "drift": int(a["drift"])}

        # We only reward going past the furthest point reached so far,
        # otherwise the agent could cheat (fall, get rescued back, drive the same part again).
        # Capped at 6 m per step in case the node index jumps.
        p = self._progress()
        length = self.env.track.length
        if p - self.last_progress < -length / 2:
            self.laps_unwrapped += 1
        elif p - self.last_progress > length / 2:
            self.laps_unwrapped -= 1
        self.last_progress = p
        u = self.laps_unwrapped * length + p
        delta = float(np.clip(u - self.frontier, 0.0, 6.0))
        self.frontier += delta
        self.total_progress += delta

        # like ML-Arena: stop 600 steps after the first kart finishes
        if self.first_finish is None and any(k.has_finished_race for k in self.env.world.karts):
            self.first_finish = self.steps
        if (self.mode != "chunk" and self.first_finish is not None
                and self.steps - self.first_finish >= AFTER_FIRST_FINISH):
            terminated = True

        on_road = bool(self.kart.is_on_road)
        boost = self._skid_boost(int(buttons["drift"]), int(buttons.get("nitro", 0)))
        boosting = (float(np.linalg.norm(self.kart.velocity))
                    > self.v_plain.get(str(self.kart.name), 1e9) + 0.5)  # we are boosting
        free = self.boost_offroad_free and boosting  # grass is ok while boosting
        reward = self.progress_scale * delta - self.time_penalty - (0.0 if on_road or free else self.offroad_penalty)
        if self.mode != "chunk":  # places gained / lost
            reward += self.overtake_bonus * (self.position - position)
        elif self.spread:  # pack start: compute the rank ourselves
            rank = self._relative_rank()
            reward += self.overtake_bonus * (self.rel_rank - rank)
            self.rel_rank = rank
        self.position = position
        if boost:
            reward += self.boost_bonus
        if self.line_coef or self.skid_match:
            reward += self._ghost_reward(bool(buttons["drift"]))
        if self.gap_coef:  # gain or loss on the leader (or on the second when we lead)
            gap = self._gap()
            if gap is not None and self.last_gap is not None:
                reward += self.gap_coef * float(np.clip(gap - self.last_gap, -6.0, 6.0))
            self.last_gap = gap
        if self.bad_item_penalty:  # drove over a banana or bubble gum
            self.bad_cooldown = max(0, self.bad_cooldown - 1)
            near = any(t in (1, 4) and math.hypot(p[0], p[2]) < 2.0
                       for p, t in canonical_from_pystk(obs)["items"])
            if near and self.bad_cooldown == 0:
                reward -= self.bad_item_penalty
                self.bad_cooldown = 10
        if self.item_bonus:
            new = canonical_from_pystk(obs)
            if (not had_item and new["powerup"] != 0) or float(new["energy"]) > energy_before + 1e-3:
                reward += self.item_bonus  # picked up an item box or nitro
        if terminated:
            reward += self.finish_bonus * (self.num_kart - position) / max(self.num_kart - 1, 1)

        truncated = self.steps >= self.limit and not terminated
        self.last_action = (steer, 2.0 * acc - 1.0)
        self.last_drift = int(buttons["drift"])
        out_info = {"progress": self.total_progress, "position": position, "on_road": on_road,
                    "mode": self.mode, "random_start": self.mode == "chunk", "spread": self.spread,
                    "league": self.mode == "league", "finished": bool(self.kart.has_finished_race),
                    "steps": self.steps,
                    "drifting": bool(buttons["drift"]), "boost": bool(boost)}
        if expert is not None:
            out_info["expert"] = expert
        return self._obs(obs), float(reward), bool(terminated), bool(truncated), out_info

    def _ghost_reward(self, drifting):
        # reward shaping from the world record ghost (training only)
        line = self.wr_lines.get(self.track_name, "missing")
        if isinstance(line, str):
            from .replays import ghost_line
            line = self.wr_lines[self.track_name] = ghost_line(self.track_name)
        if line is None:
            return 0.0
        pos, skid = line
        d2 = np.sum((pos - np.asarray(self.kart.location, dtype=np.float32)) ** 2, axis=1)
        i = int(np.argmin(d2))
        d = float(np.sqrt(d2[i]))
        r = -self.line_coef * min(d, 8.0) / 8.0
        if d < 6.0 and float(np.linalg.norm(self.kart.velocity)) > 10.0:
            r += self.skid_match * (1.0 if drifting == bool(skid[i]) else -1.0)
        return r

    def _skid_boost(self, drifting, nitro):
        # True if the skid we just released gave a boost
        v = float(np.linalg.norm(self.kart.velocity))
        name = str(self.kart.name)
        if drifting:
            self.drift_len += 1
            return False
        if self.last_drift and self.drift_len > 0:
            self.since_release, self.boost_paid = 0, False
        self.drift_len = 0
        if self.since_release is not None:
            self.since_release += 1
        in_window = self.since_release is not None and self.since_release <= 40
        if not in_window and not nitro and self.steps > 60:
            self.v_plain[name] = max(self.v_plain.get(name, 0.0), v)
        top = min(self.v_plain.get(name, 0.0), 24.0)  # so that downhills don't hide the boosts
        if in_window and not self.boost_paid and top > 15.0 and v > top + 0.5:
            self.boost_paid = True
            return True
        return False

    def close(self):
        self.single.close()
        if self.multi is not None:
            self.multi.close()
