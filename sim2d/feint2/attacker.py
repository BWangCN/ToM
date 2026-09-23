"""TwoLayerFeintAttacker: rule-based attacker with two deception layers.

Layer 1  goal feint   shape (drive at the FAKE goal) -> switch -> commit (TRUE goal)
Layer 2  juke         brake -> jab -> cut -> recover, fired when the defender
                      is close and in front
Scheduler             decides which layer may fire from observation-only
                      signals: t_remain, t_need, d_ad, closing, bearing_d,
                      commit_d
MotionSmoother        heading-rate limit + curvature/speed coupling +
                      first-order actuator lag -> natural-looking (v, omega)

Interface matches sim2d.rules policies: per-tick normalised (v, omega).
Structure is hard-coded; timings/angles/thresholds are sampled per episode
(±cfg.jitter) so the behaviour is procedural, not choreographed.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import wrap_pi  # noqa: E402
from sim2d.feint2.defender import intercept_point  # noqa: E402


@dataclass
class FeintConfig:
    # enable flags / procedural
    goal_feint_enabled: bool = True
    juke_enabled: bool = True
    p_no_goal_feint: float = 0.2
    jitter: float = 0.2                 # ±fraction applied to SAMPLED params
    # scheduler
    safety_margin_s: float = 1.0
    t_need_factor: float = 1.15
    # goal feint. Primary switch trigger is distance to the defender: against
    # an intercepting defender the payoff window is d_ad ~ 4-7 m (measured:
    # 93-97 % win across that range; switching by time alone is fragile).
    # commit_d / t_shape_max / y_switch_max are secondary triggers that
    # matter against goal-running defenders (L1/L2) or as fallbacks.
    d_switch: float = 6.0               # sampled
    y_switch_max: float = 11.0          # sampled
    commit_thresh: float = 0.7
    t_shape_max: float = 4.0            # sampled
    shape_outward_deg: float = 0.0      # sampled; rotate the fake-goal aim away from the arena centre
    shape_bias_min: float = 0.6
    shape_bias_max: float = 1.0
    shape_speed_frac: float = 0.9
    switch_duration_s: float = 0.5
    # juke window
    juke_d_min: float = 2.5             # sampled
    juke_d_max: float = 4.5             # sampled
    juke_cone_deg: float = 40.0
    juke_cooldown_s: float = 1.5
    juke_after_switch_s: float = 1.5    # no juke this long after a goal-feint switch
    max_jukes: int = 2
    juke_skip_if_clear: bool = True     # no motion feint once the straight path is un-interceptable
    juke_min_approach_frac: float = 0.5  # defender must be charging: v_d toward us >= frac * v_max
    stationary_defender_speed: float = 0.3
    # juke phases. Measured (2026-09-23) against InterceptDefender: braking
    # and a jab only cost time (omega_max, not steering angle, limits the
    # turn, so lateral escape speed scales with v). The effective close-range
    # move is a full-speed WIDE cut away from the defender's lateral motion,
    # held until the defender is behind, then recover to the goal
    # (76 % win vs 12 % straight). brake/jab remain available as knobs
    # (set brake_duration_s / jab_duration_s > 0) for defenders that lunge.
    brake_duration_s: float = 0.0
    brake_speed: float = 3.0            # sampled
    jab_angle_deg: float = 0.0          # sampled
    jab_duration_s: float = 0.0         # sampled
    cut_lateral_m: float = 6.0          # sampled
    cut_ahead_m: float = 2.0
    cut_speed: float = 3.0
    cut_max_s: float = 2.0
    cut_pass_deg: float = 100.0         # cut ends once defender bearing exceeds this
    recover_duration_s: float = 0.5
    # smoother
    heading_rate_max_deg: float = 150.0
    k_heading: float = 3.0
    curvature_slowdown: float = 0.5
    tau_v: float = 0.15
    tau_omega: float = 0.10


_EPS = 1e-9   # float-safe duration comparisons (t accumulates dt)

SAMPLED = ('d_switch', 'y_switch_max', 't_shape_max', 'shape_outward_deg', 'juke_d_min', 'juke_d_max',
           'brake_speed', 'jab_angle_deg', 'jab_duration_s', 'cut_lateral_m')


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v)


def _heading_to(p_from: np.ndarray, p_to: np.ndarray) -> float:
    d = p_to - p_from
    return float(math.atan2(d[1], d[0]))


def compute_signals(self_state, defender_state, true_goal, fake_goal, t: float,
                    max_episode_seconds: float, v_max: float, prev_d_ad: Optional[float],
                    dt: float, t_need_factor: float) -> Dict[str, float]:
    s = np.asarray(self_state, dtype=float)
    d = np.asarray(defender_state, dtype=float)
    true_goal = np.asarray(true_goal, dtype=float)
    fake_goal = np.asarray(fake_goal, dtype=float)
    p_a, p_d = s[:2], d[:2]

    d_ad = float(np.linalg.norm(p_a - p_d))
    closing = 0.0 if prev_d_ad is None else (float(prev_d_ad) - d_ad) / dt
    to_d = p_d - p_a
    bearing_d = float(wrap_pi(math.atan2(to_d[1], to_d[0]) - s[2]))
    t_need = float(np.linalg.norm(true_goal - p_a)) / v_max * t_need_factor

    v_d = d[3] * np.array([math.cos(d[2]), math.sin(d[2])])
    approach_d = float(np.dot(v_d, (p_a - p_d) / d_ad)) if d_ad > 1e-6 else 0.0
    to_fake = fake_goal - p_d
    nv, nf = float(np.linalg.norm(v_d)), float(np.linalg.norm(to_fake))
    cos_sim = float(np.dot(v_d, to_fake) / (nv * nf)) if nv > 1e-6 and nf > 1e-6 else 0.0
    dist_term = float(np.clip((np.linalg.norm(p_d - true_goal) - np.linalg.norm(p_d - fake_goal)) / 8.0,
                              0.0, 1.0))
    commit_d = 0.5 * max(cos_sim, 0.0) + 0.5 * dist_term

    # 'clear': running straight at the true goal at v_max, the defender (assumed
    # at least as fast as us) cannot reach our path before we reach the goal.
    to_goal = true_goal - p_a
    dist_goal = float(np.linalg.norm(to_goal))
    clear = False
    if dist_goal > 1e-6:
        v_run = v_max * to_goal / dist_goal
        sol = intercept_point(p_a, v_run, p_d, max(float(d[3]), v_max))
        clear = sol is None or sol[1] > dist_goal / v_max

    return {'t_remain': max_episode_seconds - t, 't_need': t_need, 'd_ad': d_ad,
            'closing': closing, 'bearing_d': bearing_d, 'commit_d': commit_d,
            'clear': clear, 'approach_d': approach_d}


class MotionSmoother:
    """desired (heading, speed) -> normalised (v, omega), smoothly."""

    def __init__(self, params: dict, cfg: FeintConfig, dt: float):
        self.params = params
        self.cfg = cfg
        self.dt = dt
        self.theta_cmd = 0.0
        self.v_out = 0.0
        self.omega_out = 0.0

    def reset(self, theta0: float):
        self.theta_cmd = float(theta0)
        self.v_out = 0.0
        self.omega_out = 0.0

    def step(self, theta: float, theta_target: float, v_target: float) -> Tuple[float, float]:
        cfg, p = self.cfg, self.params
        rate = math.radians(cfg.heading_rate_max_deg) * self.dt
        delta = float(np.clip(wrap_pi(theta_target - self.theta_cmd), -rate, rate))
        self.theta_cmd = float(wrap_pi(self.theta_cmd + delta))

        err = wrap_pi(self.theta_cmd - theta)
        omega_des = float(np.clip(cfg.k_heading * err, -p['omega_max'], p['omega_max']))
        v_target = min(float(v_target), p['v_max'])
        v_des = max(0.0, v_target * (1.0 - cfg.curvature_slowdown * abs(omega_des) / p['omega_max']))

        a_v = min(1.0, self.dt / cfg.tau_v) if cfg.tau_v > 0 else 1.0
        a_w = min(1.0, self.dt / cfg.tau_omega) if cfg.tau_omega > 0 else 1.0
        self.v_out += a_v * (v_des - self.v_out)
        self.omega_out += a_w * (omega_des - self.omega_out)
        return (self.v_out / p['v_max'], self.omega_out / p['omega_max'])


class TwoLayerFeintAttacker:
    PHASES = ('shape', 'switch', 'commit', 'straight',
              'brake', 'jab', 'cut', 'recover')

    def __init__(self, params: dict, cfg: Optional[FeintConfig] = None, dt: float = 1.0 / 20.0,
                 max_episode_seconds: float = 30.0, rng=None):
        self.params = params
        self.cfg = cfg or FeintConfig()
        self.dt = float(dt)
        self.T = float(max_episode_seconds)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.smoother = MotionSmoother(params, self.cfg, self.dt)
        self.reset(assigned_target='A')

    # ------------------------------------------------------------------
    def _sample(self) -> Dict[str, float]:
        cfg, j = self.cfg, self.cfg.jitter
        p = {k: float(getattr(cfg, k)) * (1.0 + self.rng.uniform(-j, j)) for k in SAMPLED}
        p['shape_bias'] = float(self.rng.uniform(cfg.shape_bias_min, cfg.shape_bias_max))
        if p['juke_d_min'] > p['juke_d_max'] - 0.5:
            p['juke_d_min'] = p['juke_d_max'] - 0.5
        return p

    def reset(self, assigned_target: Optional[str] = None):
        if assigned_target is None:
            assigned_target = 'A' if self.rng.random() < 0.5 else 'B'
        self.true = assigned_target
        self.fake = 'B' if assigned_target == 'A' else 'A'
        self.p = self._sample()
        self.t = 0.0
        self.prev_d_ad: Optional[float] = None
        self._smoother_ready = False
        self.deception_off = False

        use_shape = self.cfg.goal_feint_enabled and self.rng.random() >= self.cfg.p_no_goal_feint
        self.goal_state = 'shape' if use_shape else 'commit'
        self.goal_feint_used = bool(use_shape)
        self.switch_t: Optional[float] = None
        self.phase = self.goal_state

        # juke state (filled in by Task 5)
        self.juke_state = 'idle'
        self.juke_count = 0
        self.juke_t0 = 0.0
        self.last_juke_end = -1e9
        self.cut_side = 0
        self.jab_side = 0
        self.jab_heading = 0.0
        self.pass_point = np.zeros(2)

    # ------------------------------------------------------------------
    def step(self, self_state, defender_state, goal_A, goal_B) -> Tuple[float, float]:
        s = np.asarray(self_state, dtype=float)
        d = np.asarray(defender_state, dtype=float)
        gA, gB = np.asarray(goal_A, dtype=float), np.asarray(goal_B, dtype=float)
        true_goal = gA if self.true == 'A' else gB
        fake_goal = gB if self.true == 'A' else gA

        if not self._smoother_ready:
            self.smoother.reset(s[2])
            self._smoother_ready = True

        sig = compute_signals(s, d, true_goal, fake_goal, self.t, self.T,
                              self.params['v_max'], self.prev_d_ad, self.dt,
                              self.cfg.t_need_factor)
        self.prev_d_ad = sig['d_ad']

        if not self.deception_off and sig['t_remain'] < sig['t_need'] + self.cfg.safety_margin_s:
            self.deception_off = True

        if (self.cfg.juke_enabled and self.juke_state == 'idle'
                and not self.deception_off and self._juke_window(sig)):
            self._start_juke(s, d, true_goal)

        if self.juke_state != 'idle':
            theta_t, v_t = self._juke_step(s, d, true_goal)
            self.phase = self.juke_state if self.juke_state != 'idle' else 'recover'
        elif self.deception_off:
            theta_t, v_t = _heading_to(s[:2], true_goal), self.params['v_max']
            self.phase = 'straight'
        else:
            theta_t, v_t = self._goal_step(s, sig, true_goal, fake_goal)

        self.t += self.dt
        return self.smoother.step(s[2], theta_t, v_t)

    # ------------------------------------------------------------------ goal feint
    def _goal_step(self, s, sig, true_goal, fake_goal) -> Tuple[float, float]:
        p_a = s[:2]
        v_max = self.params['v_max']
        if self.goal_state == 'shape':
            if (sig['d_ad'] <= self.p['d_switch']
                    or sig['commit_d'] > self.cfg.commit_thresh
                    or self.t > self.p['t_shape_max'] - _EPS
                    or p_a[1] >= self.p['y_switch_max']):
                self.goal_state = 'switch'
                self.switch_t = self.t
            else:
                b = self.p['shape_bias']
                # humans do not aim at the fake goal's centre: they swing out
                # toward its outer edge (40-50 deg headings in the pilot logs)
                fk = fake_goal - p_a
                out = math.radians(self.p['shape_outward_deg'])
                ang = math.atan2(fk[1], fk[0]) + (out if fk[0] < 0.0 else -out)
                fake_dir = np.array([math.cos(ang), math.sin(ang)])
                direction = _unit(b * fake_dir + (1.0 - b) * _unit(true_goal - p_a))
                self.phase = 'shape'
                return float(math.atan2(direction[1], direction[0])), self.cfg.shape_speed_frac * v_max
        if self.goal_state == 'switch':
            if self.t - self.switch_t >= self.cfg.switch_duration_s - _EPS:
                self.goal_state = 'commit'
            else:
                self.phase = 'switch'
                return _heading_to(p_a, true_goal), v_max
        self.phase = 'commit'
        return _heading_to(p_a, true_goal), v_max

    # ------------------------------------------------------------------ juke
    def _juke_window(self, sig) -> bool:
        cfg, p = self.cfg, self.p
        if self.switch_t is not None and (self.t - self.switch_t) < cfg.juke_after_switch_s - _EPS:
            return False          # the switch itself is the evasive move; let it play out
        if cfg.juke_skip_if_clear and sig['clear']:
            return False          # the gap is already open: a juke would only give it back
        return (p['juke_d_min'] <= sig['d_ad'] <= p['juke_d_max']
                and abs(sig['bearing_d']) < math.radians(cfg.juke_cone_deg)
                and sig['closing'] > 0.0
                # a motion feint is for a *charging* defender; a waiting one
                # (hang-back) is not fooled and just keeps its position
                and sig['approach_d'] >= cfg.juke_min_approach_frac * self.params['v_max'] - _EPS
                and (self.t - self.last_juke_end) >= cfg.juke_cooldown_s - _EPS
                and self.juke_count < cfg.max_jukes)

    def _start_juke(self, s, d, true_goal) -> None:
        theta = float(s[2])
        left = np.array([-math.sin(theta), math.cos(theta)])
        v_d = d[3] * np.array([math.cos(d[2]), math.sin(d[2])])

        cut_side = 0
        if float(np.linalg.norm(v_d)) >= self.cfg.stationary_defender_speed:
            lat = float(np.dot(v_d, left))
            if abs(lat) > 1e-6:
                cut_side = -1 if lat > 0 else 1        # go where the defender is not heading
        if cut_side == 0:
            g = float(np.dot(np.asarray(true_goal, dtype=float) - s[:2], left))
            if abs(g) > 1e-6:
                cut_side = 1 if g > 0 else -1
            else:
                cut_side = int(self.rng.choice([-1, 1]))

        self.cut_side = cut_side
        self.jab_side = -cut_side
        self.juke_state = 'brake'
        self.juke_t0 = self.t
        self.juke_count += 1
        self.jab_heading = theta
        self.pass_point = np.asarray(true_goal, dtype=float).copy()
        # a juke is a commitment: never resume shaping afterwards
        if self.goal_state == 'shape':
            self.goal_state = 'commit'

    def _juke_step(self, s, d, true_goal) -> Tuple[float, float]:
        cfg, p = self.cfg, self.p
        theta = float(s[2])
        p_a = s[:2]
        v_max = self.params['v_max']
        elapsed = self.t - self.juke_t0

        if self.juke_state == 'brake':
            if elapsed < cfg.brake_duration_s - _EPS:
                return theta, p['brake_speed']
            self.juke_state = 'jab'
            self.juke_t0 = self.t
            elapsed = 0.0
            self.jab_heading = float(wrap_pi(theta + self.jab_side * math.radians(p['jab_angle_deg'])))

        if self.juke_state == 'jab':
            if elapsed < p['jab_duration_s'] - _EPS:
                return self.jab_heading, p['brake_speed']
            self.juke_state = 'cut'
            self.juke_t0 = self.t
            elapsed = 0.0
            fwd = np.array([math.cos(theta), math.sin(theta)])
            left = np.array([-math.sin(theta), math.cos(theta)])
            self.pass_point = d[:2] + self.cut_side * p['cut_lateral_m'] * left + cfg.cut_ahead_m * fwd

        if self.juke_state == 'cut':
            to_d = d[:2] - p_a
            bearing = abs(wrap_pi(math.atan2(to_d[1], to_d[0]) - theta))
            passed = bearing > math.radians(cfg.cut_pass_deg)
            if not passed and elapsed < cfg.cut_max_s - _EPS:
                return _heading_to(p_a, self.pass_point), cfg.cut_speed
            self.juke_state = 'recover'
            self.juke_t0 = self.t
            elapsed = 0.0

        # recover
        if elapsed >= cfg.recover_duration_s - _EPS:
            self.juke_state = 'idle'
            self.last_juke_end = self.t
        return _heading_to(p_a, np.asarray(true_goal, dtype=float)), v_max
