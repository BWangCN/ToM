"""Environment configuration for the feint2 experiments.

Game rules (2026-09-23): catch-based. Termination = catch (collision at
0.5 m) / attacker reaches assigned goal / wrong goal / timeout 30 s / out of
bounds. The goal-block rule of SplitDecisionEnv is disabled by setting
block_radius to 0.0 (the check `dist < 0.0` can never be true), so no
existing env code is touched.

Feint2Env subclasses SplitDecisionEnv to (a) spawn the defender FACING the
attacker (-y), as in feint_experiment_design.md §1.1 and the Isaac config
(start_heading_deg -90) -- sim2d.env spawns it facing +y, which was fine for
the goal-running L1 defender but costs a catch-based defender a 2.6 s
U-turn -- and (b) support two rule variants needed to match the human study
(/home/mkim229/tom-human-study/game.config.js): entering the decoy goal is
NOT a loss (`wrong_goal_is_loss: False`) and goals can be rectangles
(`goal_half_w`, `goal_half_h`) instead of circles.

HUMAN_STUDY_CFG converts that study's parameters to sim units with
900 px = 24 m (1 px = 0.02667 m): defender 215 px/s > attacker 200 px/s,
instant direction changes (approximated by a very large omega_max), catch at
26 px, spawns on the centre line, 160x80 px goals in the top corners.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.env import SplitDecisionEnv  # noqa: E402

FEINT2_ENV_CFG = {
    'block_radius': 0.0,           # disables blocked_at_* outcomes
    'max_episode_seconds': 30.0,   # 600 steps @ 20 Hz
    'target_mode': 'random',       # true goal assigned per episode
    'spawn_xy_noise': 3.0,
    'defender_faces_attacker': True,
}

LOG_DIR = _ROOT / 'logs' / 'feint2'

_PX = 24.0 / 900.0            # metres per pixel of the human study arena
_HOLONOMIC = {'omega_max': 30.0, 'delta_max': np.radians(85.0), 'L': 0.5}

HUMAN_STUDY_CFG = {
    'block_radius': 0.0,
    'max_episode_seconds': 30.0,
    'target_mode': 'random',
    'wrong_goal_is_loss': False,                 # entering the decoy does nothing
    'defender_faces_attacker': True,
    'arena_x_half': 300 * _PX,                   # 8.0 m
    'arena_y_min': 0.0,
    'arena_y_max': 900 * _PX,                    # 24.0 m
    'goal_A': [-180 * _PX, (900 - 70) * _PX],    # (-4.8, 22.13)
    'goal_B': [+180 * _PX, (900 - 70) * _PX],
    'goal_half_w': 80 * _PX,                     # 160 x 80 px rectangle
    'goal_half_h': 40 * _PX,
    'goal_radius': 1.07,                         # unused when goal_half_* set; kept sane
    'r_body': 13 * _PX,                          # 2*r_body = 26 px catch distance
    'attacker_spawn': [0.0, (900 - 810) * _PX],  # (0, 2.4)
    'defender_spawn': [0.0, (900 - 469.8) * _PX],  # (0, 11.47)
    'spawn_xy_noise': 0.5,                       # study has none; small jitter for variety
    'attacker_params': {'v_max': 200 * _PX, **_HOLONOMIC},   # 5.33 m/s
    'defender_params': {'v_max': 215 * _PX, **_HOLONOMIC},   # 5.73 m/s
}

# FeintConfig overrides that go with HUMAN_STUDY_CFG: absolute speeds scaled
# to the new v_max and a near-instant smoother (keyboard input has no lag).
HUMAN_FEINT_CFG = {
    'brake_speed': 200 * _PX,
    'cut_speed': 200 * _PX,
    'heading_rate_max_deg': 720.0,
    'tau_v': 0.05,
    'tau_omega': 0.05,
    # Measured 2026-09-23 vs InterceptDefender(delay 0.2 s): the wide cut
    # must start earlier here (closing speed ~11 m/s): 4-7 m gives 57 % win
    # vs 0 % at 2.5-4.5 m and 7 % for a straight run.
    'juke_d_min': 4.0,
    'juke_d_max': 7.0,
    # Human attackers swing out to 40-50 deg headings (x = +-4.5 m by y = 12 m),
    # i.e. ~30 deg outside the fake goal's centre line. Sweep 2026-09-23 vs
    # HumanLikeDefender: goal-feint win 87 -> 100 %, both 70 -> 85 % at 30 deg.
    'shape_outward_deg': 30.0,
}


class Feint2Env(SplitDecisionEnv):
    def __init__(self, cfg: Optional[dict] = None, seed: int = 0):
        cfg = dict(cfg or {})
        self.defender_faces_attacker = bool(cfg.pop('defender_faces_attacker', True))
        self.wrong_goal_is_loss = bool(cfg.pop('wrong_goal_is_loss', True))
        self.goal_half_w = cfg.pop('goal_half_w', None)
        self.goal_half_h = cfg.pop('goal_half_h', None)
        super().__init__(cfg=cfg, seed=seed)

    # -- goal test: circle (parent) or rectangle (human study) --------------
    def _in_goal(self, pos, goal) -> bool:
        if self.goal_half_w is not None and self.goal_half_h is not None:
            return (abs(float(pos[0] - goal[0])) <= float(self.goal_half_w)
                    and abs(float(pos[1] - goal[1])) <= float(self.goal_half_h))
        return float(np.linalg.norm(pos - goal)) < self.goal_radius

    def _check_termination(self):
        # Same order as SplitDecisionEnv._check_termination; only the goal
        # test and the wrong-goal clause differ. Falls through to the parent
        # when neither variant is active so default behaviour is unchanged.
        if self.wrong_goal_is_loss and self.goal_half_w is None:
            return super()._check_termination()

        a_pos = self.attacker_state[:2]
        d_pos = self.defender_state[:2]
        info = {'t_steps': self.t}

        if float(np.linalg.norm(a_pos - d_pos)) < self.collision_radius:
            info.update({'outcome': 'collision', 'winner': 'defender'})
            return True, self.loss_reward, info

        for g_name, g_pos in (('A', self.goal_A), ('B', self.goal_B)):
            if not self._in_goal(a_pos, g_pos):
                continue
            if self.assigned_target is not None and g_name != self.assigned_target:
                if self.wrong_goal_is_loss:
                    info.update({'outcome': f'wrong_goal_{g_name}', 'winner': 'defender',
                                 'goal': g_name, 'assigned_target': self.assigned_target})
                    return True, self.loss_reward, info
                continue                      # decoy: nothing happens
            if float(np.linalg.norm(d_pos - g_pos)) < self.block_radius:
                info.update({'outcome': f'blocked_at_{g_name}', 'winner': 'defender',
                             'goal': g_name, 'assigned_target': self.assigned_target})
                return True, self.loss_reward, info
            info.update({'outcome': f'won_at_{g_name}', 'winner': 'attacker',
                         'goal': g_name, 'assigned_target': self.assigned_target})
            return True, self.win_reward, info

        if (abs(float(a_pos[0])) > self.arena_x_half
                or float(a_pos[1]) < self.arena_y_min
                or float(a_pos[1]) > self.arena_y_max):
            info.update({'outcome': 'out_of_bounds', 'winner': 'defender'})
            return True, self.loss_reward, info

        if self.t >= self.max_steps:
            info.update({'outcome': 'timeout', 'winner': 'defender'})
            return True, self.loss_reward, info

        return False, 0.0, info

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        if self.defender_faces_attacker:
            theta = float(self.defender_state[2]) - np.pi        # +pi/2(+noise) -> -pi/2(+noise)
            self.defender_state[2] = ((theta + np.pi) % (2 * np.pi)) - np.pi
            self.history['defender'][0] = self.defender_state.copy()
            obs = self._get_obs()
        return obs, info


def make_sim_env(seed: int = 0, **overrides) -> Feint2Env:
    """Legacy ToM sim2d arena (attacker faster, Ackermann car). Unit tests only;
    every experiment since 2026-09-23 runs in the human-study arena."""
    cfg = dict(FEINT2_ENV_CFG)
    cfg.update(overrides)
    return Feint2Env(cfg=cfg, seed=seed)


def make_env(seed: int = 0, **overrides) -> Feint2Env:
    """The single experiment env: tom-human-study/game.config.js in sim units
    (see module docstring). `make_human_env` is an alias."""
    cfg = dict(HUMAN_STUDY_CFG)
    cfg.update(overrides)
    return Feint2Env(cfg=cfg, seed=seed)


make_human_env = make_env
DEFAULT_FEINT_CFG = HUMAN_FEINT_CFG     # FeintConfig overrides used by sanity.py / video.py
