"""InterceptDefender: catch-based, reactive rule defender.

Every tick the defender assumes the attacker keeps its current velocity and
solves for the earliest point it can reach at the same time as the attacker
(|p_a + v_a t - p_d| = v_max t). It drives at that point (mode 'intercept').
If no such point exists (attacker too fast / already past), it falls back to
standing on the attacker -> predicted-goal line, at least `block_ahead_m`
ahead of the attacker (mode 'block'); the predicted goal is the L1-style
constant-velocity extrapolation over `horizon_s`.

Because the target is computed from the attacker's *current* velocity, a
goal feint (velocity toward the fake goal) sends the defender to the wrong
interception point, and a jab shifts the near-range target to the jab side.

reaction_delay_s: the defender acts on the attacker state observed
`reaction_delay_s` ago (models human latency; 0 disables).

Exposes `last_target` ('A'/'B') so SplitDecisionEnv logs it in
history['defender_target'], plus `mode` and `target_xy` for tests/plots.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import goto_normalized, wrap_pi  # noqa: E402


def intercept_point(p_a: np.ndarray, v_a: np.ndarray, p_d: np.ndarray,
                    v_d_max: float) -> Optional[Tuple[np.ndarray, float]]:
    """Earliest (point, t) with |p_a + v_a t - p_d| = v_d_max t, t > 0. None if unreachable."""
    r = p_a - p_d
    a = float(np.dot(v_a, v_a) - v_d_max ** 2)
    b = 2.0 * float(np.dot(r, v_a))
    c = float(np.dot(r, r))
    if abs(a) < 1e-9:
        if abs(b) < 1e-9:
            return None
        t = -c / b
        return (p_a + v_a * t, t) if t > 0 else None
    disc = b * b - 4.0 * a * c
    if disc < 0:
        return None
    sq = float(np.sqrt(disc))
    ts = [t for t in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)) if t > 0]
    if not ts:
        return None
    t = min(ts)
    return p_a + v_a * t, t


class InterceptDefender:
    def __init__(self, params: dict, horizon_s: float = 1.5, block_ahead_m: float = 3.0,
                 reaction_delay_s: float = 0.2, dt: float = 1.0 / 20.0):
        self.params = params
        self.horizon_s = float(horizon_s)
        self.block_ahead_m = float(block_ahead_m)
        self.delay_steps = int(round(float(reaction_delay_s) / dt))
        self._buf: deque = deque(maxlen=self.delay_steps + 1)
        self.last_target: Optional[str] = None
        self.mode: str = 'block'
        self.target_xy: np.ndarray = np.zeros(2)
        self.t_intercept: Optional[float] = None

    def reset(self):
        self._buf.clear()
        self.last_target = None
        self.mode = 'block'
        self.target_xy = np.zeros(2)
        self.t_intercept = None

    def step(self, self_state, attacker_state, goal_A, goal_B) -> Tuple[float, float]:
        self._buf.append(np.asarray(attacker_state, dtype=float).copy())
        obs = self._buf[0]                      # oldest available = delayed view
        ax, ay, atheta, av = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        p_a = np.array([ax, ay])
        v_a = av * np.array([np.cos(atheta), np.sin(atheta)])
        gA = np.asarray(goal_A, dtype=float)
        gB = np.asarray(goal_B, dtype=float)
        p_d = np.asarray(self_state[:2], dtype=float)

        pred = p_a + v_a * self.horizon_s
        self.last_target = 'A' if np.linalg.norm(pred - gA) <= np.linalg.norm(pred - gB) else 'B'
        goal = gA if self.last_target == 'A' else gB

        sol = intercept_point(p_a, v_a, p_d, self.params['v_max'])
        if sol is not None:
            self.mode = 'intercept'
            self.target_xy, self.t_intercept = sol[0], sol[1]
        else:
            self.mode = 'block'
            self.t_intercept = None
            to_goal = goal - p_a
            dist = float(np.linalg.norm(to_goal))
            if dist > 1e-9:
                u = to_goal / dist
                s = float(np.clip(np.dot(p_d - p_a, u), self.block_ahead_m, dist))
                self.target_xy = p_a + s * u
            else:
                self.target_xy = p_a.copy()

        return goto_normalized(self_state, (float(self.target_xy[0]), float(self.target_xy[1])),
                               self.params)


def goto_reversible(self_state, target_xy, params: dict, K_omega: float = 10.0,
                    v_floor: float = 0.5) -> Tuple[float, float]:
    """Holonomic-ish goto for the bicycle body: drive forward when the target is
    within 90 deg of the heading, otherwise reverse (v < 0) with the *back* of
    the body steered at the target. Speed is the projection v_max*cos(err),
    floored at v_floor*v_max so Ackermann coupling never freezes the yaw.
    The human-study defender is holonomic; this stops the car body from
    drawing U-turn loops when its hang-back point is behind it."""
    x, y, theta = float(self_state[0]), float(self_state[1]), float(self_state[2])
    dx, dy = float(target_xy[0]) - x, float(target_xy[1]) - y
    if float(np.hypot(dx, dy)) < 0.2:
        return (0.0, 0.0)
    desired = float(np.arctan2(dy, dx))
    err_f = wrap_pi(desired - theta)
    if abs(err_f) <= np.pi / 2.0:
        sign, err = 1.0, err_f
    else:
        sign, err = -1.0, wrap_pi(desired - theta - np.pi)
    omega = float(np.clip(K_omega * err, -params['omega_max'], params['omega_max']))
    v = sign * max(float(np.cos(err)), v_floor)
    return (v, omega / params['omega_max'])


class HumanLikeDefender:
    """Defender fitted to the human pilot logs (sim2d/feint2/human_logs.py,
    20 rounds, 2026-09-23). Two modes:

    hang_back (d_ad > commit_dist_m):
        stand `ahead_m` in front of the attacker on the goal side and
        shadow its x, but never retreat past `hold_line_from_goal_m` below
        the goal line. This reproduces the observed "move back to gain
        time" + guard-the-line behaviour (defender median 4.6 m ahead of the
        attacker, 8.6 m below the goal line).
    commit (d_ad <= commit_dist_m):
        drive at the attacker's interception point, re-solved every tick,
        BUT a change of the commanded direction by >= `reversal_deg` is only
        accepted `hold_s` after the previous accepted change (observed
        commanded-direction hold ~0.7 s between >=45° changes). Small
        corrections are free; reversals are what a feint makes expensive.

    Both modes see the attacker `reaction_delay_s` late (observed 0.4 s).
    Motion uses `goto_reversible` (can back up) because the human body was
    holonomic; the forward-only `goto_normalized` made it loop.
    """

    def __init__(self, params: dict, ahead_m: float = 4.6, hold_line_from_goal_m: float = 8.6,
                 commit_dist_m: float = 3.5, hold_s: float = 0.7, reversal_deg: float = 45.0,
                 reaction_delay_s: float = 0.4,
                 goal_line_y: float = (900 - 70) * 24.0 / 900.0, dt: float = 1.0 / 20.0):
        self.params = params
        self.ahead_m = float(ahead_m)
        self.hold_line_from_goal_m = float(hold_line_from_goal_m)
        self.commit_dist_m = float(commit_dist_m)
        self.hold_s = float(hold_s)
        self.reversal_rad = float(np.radians(reversal_deg))
        self.goal_line_y = float(goal_line_y)
        self.dt = float(dt)
        self.delay_steps = int(round(float(reaction_delay_s) / dt))
        self._buf: deque = deque(maxlen=self.delay_steps + 1)
        self.last_target: Optional[str] = None
        self.mode: str = 'hang_back'
        self.target_xy: np.ndarray = np.zeros(2)
        self._commit_dir: Optional[float] = None      # accepted commanded direction (rad)
        self._commit_t: float = -1e9                   # time it was accepted
        self._t: float = 0.0

    def reset(self):
        self._buf.clear()
        self.last_target = None
        self.mode = 'hang_back'
        self.target_xy = np.zeros(2)
        self._commit_dir = None
        self._commit_t = -1e9
        self._t = 0.0

    def step(self, self_state, attacker_state, goal_A, goal_B) -> Tuple[float, float]:
        self._buf.append(np.asarray(attacker_state, dtype=float).copy())
        obs = self._buf[0]
        ax, ay, atheta, av = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        p_a = np.array([ax, ay])
        v_a = av * np.array([np.cos(atheta), np.sin(atheta)])
        gA = np.asarray(goal_A, dtype=float)
        gB = np.asarray(goal_B, dtype=float)
        p_d = np.asarray(self_state[:2], dtype=float)

        pred = p_a + v_a * 1.5
        self.last_target = 'A' if np.linalg.norm(pred - gA) <= np.linalg.norm(pred - gB) else 'B'

        d_ad = float(np.linalg.norm(p_d - p_a))
        t = self._t
        self._t += self.dt

        if d_ad <= self.commit_dist_m:
            self.mode = 'commit'
            sol = intercept_point(p_a, v_a, p_d, self.params['v_max'])
            want = sol[0] if sol is not None else p_a.copy()
            dvec = want - p_d
            want_dir = float(np.arctan2(dvec[1], dvec[0])) if np.linalg.norm(dvec) > 1e-6 else self._commit_dir
            if want_dir is None:
                self.target_xy = want
            elif (self._commit_dir is None
                    or abs(wrap_pi(want_dir - self._commit_dir)) < self.reversal_rad
                    or t - self._commit_t >= self.hold_s):
                # small correction, or the hold has expired: accept the new direction
                if self._commit_dir is None or abs(wrap_pi(want_dir - self._commit_dir)) >= self.reversal_rad:
                    self._commit_t = t
                self._commit_dir = want_dir
                self.target_xy = want
            else:
                # reversal requested inside the hold: keep going the committed way
                self.target_xy = p_d + 3.0 * np.array([np.cos(self._commit_dir), np.sin(self._commit_dir)])
        else:
            self.mode = 'hang_back'
            self._commit_dir = None
            y_hold = self.goal_line_y - self.hold_line_from_goal_m
            y_t = min(max(ay + self.ahead_m, y_hold), self.goal_line_y - 1.0)
            self.target_xy = np.array([ax, y_t])

        return goto_reversible(self_state, self.target_xy, self.params)
