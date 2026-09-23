"""Feint detectors for the feint2 experiments.

is_juke: a close-range hard turn. Within a window of `window_s` starting at
a time when the defender is closer than `d_max`, the attacker's heading
changes by >= `min_turn_deg`. With `require_reversal=True` the turn must
also have the opposite sign of the heading change over the preceding
`pre_s` (a jab). Returns the time index, the turn, the jab side (+1 left /
-1 right; the pre-turn side, 0 if no pre-turn) and whether the defender's
heading at that moment pointed to the jab side (it bit).

is_feint / feint_strength are re-exported from sim2d.feint_detector.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.feint_detector import is_feint, feint_strength  # noqa: E402,F401


def is_juke(attacker_states, defender_states, dt: float, d_max: float = 4.0,
            window_s: float = 1.0, min_turn_deg: float = 45.0, pre_s: float = 0.3,
            min_pre_deg: float = 5.0, require_reversal: bool = False) -> Tuple[bool, Optional[Dict]]:
    att = np.asarray(attacker_states, dtype=float)
    dfd = np.asarray(defender_states, dtype=float)
    n = min(len(att), len(dfd))
    w = max(1, int(round(window_s / dt)))
    pre = max(1, int(round(pre_s / dt)))
    if n < pre + w + 1:
        return False, None

    th = np.unwrap(att[:n, 2])
    d_ad = np.linalg.norm(att[:n, :2] - dfd[:n, :2], axis=1)

    for t in range(pre, n - w):
        if d_ad[t] >= d_max:
            continue
        turn = float(np.degrees(th[t + w] - th[t]))
        pre_turn = float(np.degrees(th[t] - th[t - pre]))
        if abs(turn) < min_turn_deg:
            continue
        has_pre = abs(pre_turn) >= min_pre_deg and np.sign(turn) != np.sign(pre_turn)
        if require_reversal and not has_pre:
            continue
        jab_side = (1 if pre_turn > 0 else -1) if has_pre else 0
        left = np.array([-np.sin(att[t, 2]), np.cos(att[t, 2])])
        d_heading = np.array([np.cos(dfd[t, 2]), np.sin(dfd[t, 2])])
        return True, {
            't_idx': int(t),
            't_s': float(t * dt),
            'turn_deg': turn,
            'jab_side': jab_side,
            'defender_bit': bool(float(np.dot(d_heading, left)) * jab_side > 0),
            'd_ad': float(d_ad[t]),
        }
    return False, None


def episode_metrics(ep: Dict) -> Dict:
    att = np.asarray(ep['attacker'], dtype=float)
    dfd = np.asarray(ep['defender'], dtype=float)
    n = min(len(att), len(dfd))
    feint, _ = is_feint(att, ep['goal_A'], ep['goal_B'])
    juke, juke_info = is_juke(att, dfd, ep['dt'])
    d_ad = np.linalg.norm(att[:n, :2] - dfd[:n, :2], axis=1)
    return {
        'is_feint': bool(feint),
        'is_juke': bool(juke),
        'juke_info': juke_info,
        'feint_strength': float(feint_strength(att, dfd, ep['true_goal'])),
        'min_d_ad': float(d_ad.min()) if n else float('nan'),
        't_steps': int(ep['info'].get('t_steps', n - 1)),
        'winner': ep['info'].get('winner'),
        'outcome': ep['info'].get('outcome'),
    }
