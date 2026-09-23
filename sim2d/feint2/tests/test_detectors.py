import numpy as np

from sim2d.feint2.detectors import is_juke, episode_metrics

DT = 0.05


def _traj(headings_deg, x=0.0, y0=10.0, v=2.0):
    """Attacker states along +y with a prescribed heading time series."""
    n = len(headings_deg)
    th = np.radians(headings_deg)
    states = np.zeros((n, 5))
    states[:, 2] = th
    states[:, 3] = v
    states[:, 0] = x
    states[:, 1] = y0 + np.arange(n) * v * DT
    return states


def _defender_near(att, dy=2.0, heading_deg=-90.0):
    d = att.copy()
    d[:, 1] = att[:, 1] + dy
    d[:, 2] = np.radians(heading_deg)
    return d


def test_juke_detected_on_jab_then_cut():
    # 0.3 s jab: heading 90 -> 120 (left), then 1.0 s cut back to 40 (right, 80 deg)
    jab = np.linspace(90, 120, 6)
    cut = np.linspace(120, 40, 20)
    hold = np.full(20, 40.0)
    att = _traj(np.concatenate([np.full(10, 90.0), jab, cut, hold]))
    dfd = _defender_near(att, dy=2.0)
    ok, info = is_juke(att, dfd, DT)
    assert ok
    assert info['jab_side'] == 1
    assert info['turn_deg'] < -45.0


def test_no_juke_when_defender_far():
    jab = np.linspace(90, 120, 6)
    cut = np.linspace(120, 40, 20)
    att = _traj(np.concatenate([np.full(10, 90.0), jab, cut, np.full(20, 40.0)]))
    dfd = _defender_near(att, dy=8.0)
    ok, _ = is_juke(att, dfd, DT)
    assert not ok


def test_monotone_turn_counts_only_without_reversal_requirement():
    # a single 80 deg turn in one direction: a wide cut (default) but not a
    # jab+cut reversal (require_reversal=True)
    turn = np.linspace(90, 170, 26)
    att = _traj(np.concatenate([np.full(10, 90.0), turn, np.full(20, 170.0)]))
    dfd = _defender_near(att, dy=2.0)
    ok, info = is_juke(att, dfd, DT)
    assert ok and info['jab_side'] == 0
    ok2, _ = is_juke(att, dfd, DT, require_reversal=True)
    assert not ok2


def test_episode_metrics_keys():
    att = _traj(np.full(30, 90.0))
    dfd = _defender_near(att, dy=3.0)
    ep = {
        'attacker': att, 'defender': dfd, 'dt': DT,
        'goal_A': np.array([-8.0, 20.0]), 'goal_B': np.array([8.0, 20.0]),
        'true_goal': np.array([8.0, 20.0]),
        'info': {'t_steps': 29, 'winner': 'defender', 'outcome': 'timeout'},
        'phases': ['commit'] * 29,
    }
    m = episode_metrics(ep)
    assert set(m) >= {'is_feint', 'is_juke', 'juke_info', 'feint_strength',
                      'min_d_ad', 't_steps', 'winner', 'outcome'}
    assert abs(m['min_d_ad'] - 3.0) < 1e-6
    assert m['is_feint'] is False and m['is_juke'] is False
