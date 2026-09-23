"""Environment configuration for the feint2 experiments.

Game rules (2026-09-23): catch-based. Termination = catch (collision at
0.5 m) / attacker reaches assigned goal / wrong goal / timeout 30 s / out of
bounds. The goal-block rule of SplitDecisionEnv is disabled by setting
block_radius to 0.0 (the check `dist < 0.0` can never be true), so no
existing env code is touched.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.env import SplitDecisionEnv  # noqa: E402

FEINT2_ENV_CFG = {
    'block_radius': 0.0,           # disables blocked_at_* outcomes
    'max_episode_seconds': 30.0,   # 600 steps @ 20 Hz
    'target_mode': 'random',       # true goal assigned per episode
    'spawn_xy_noise': 3.0,
}

LOG_DIR = _ROOT / 'logs' / 'feint2'


def make_env(seed: int = 0, **overrides) -> SplitDecisionEnv:
    cfg = dict(FEINT2_ENV_CFG)
    cfg.update(overrides)
    return SplitDecisionEnv(cfg=cfg, seed=seed)
