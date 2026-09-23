"""Environment configuration for the feint2 experiments.

Game rules (2026-09-23): catch-based. Termination = catch (collision at
0.5 m) / attacker reaches assigned goal / wrong goal / timeout 30 s / out of
bounds. The goal-block rule of SplitDecisionEnv is disabled by setting
block_radius to 0.0 (the check `dist < 0.0` can never be true), so no
existing env code is touched.

Feint2Env subclasses SplitDecisionEnv only to spawn the defender FACING the
attacker (-y), as in feint_experiment_design.md §1.1 and the Isaac config
(start_heading_deg -90). sim2d.env spawns it facing +y, which was fine for
the goal-running L1 defender but costs a catch-based defender a 2.6 s
U-turn before it can do anything.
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


class Feint2Env(SplitDecisionEnv):
    def __init__(self, cfg: Optional[dict] = None, seed: int = 0):
        cfg = dict(cfg or {})
        self.defender_faces_attacker = bool(cfg.pop('defender_faces_attacker', True))
        super().__init__(cfg=cfg, seed=seed)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        if self.defender_faces_attacker:
            theta = float(self.defender_state[2]) - np.pi        # +pi/2(+noise) -> -pi/2(+noise)
            self.defender_state[2] = ((theta + np.pi) % (2 * np.pi)) - np.pi
            self.history['defender'][0] = self.defender_state.copy()
            obs = self._get_obs()
        return obs, info


def make_env(seed: int = 0, **overrides) -> Feint2Env:
    cfg = dict(FEINT2_ENV_CFG)
    cfg.update(overrides)
    return Feint2Env(cfg=cfg, seed=seed)
