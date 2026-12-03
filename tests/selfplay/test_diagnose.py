"""Helpers of the token-against-expert diagnosis (no GPU)."""
import numpy as np

from selfplay.diagnose import report
from selfplay.diagnose.games import game_stats
from selfplay.diagnose.paths import clip_unit


def test_clip_unit_matches_the_executed_command():
    from feint_cr2.policy import clip_unit as ref
    for c in ([0.3, -0.2], [3.0, 4.0], [0.0, 0.0], [-1.0, 1.0]):
        assert np.allclose(clip_unit(c), ref(c))
    assert np.allclose(clip_unit(np.array([[[3.0, 4.0], [0.1, 0.1]]])), [[[0.6, 0.8], [0.1, 0.1]]])


def test_distance_by_position_averages_over_samples():
    t = np.zeros((2, 8, 2))
    one = np.ones((2, 8, 2)) * [3.0, 4.0]
    assert np.allclose(report.dist(one, t), 5.0)
    k = np.stack([one, -one, np.zeros_like(one)], 1)             # three expert samples per example
    assert np.allclose(report.dist(k, t), 10.0 / 3)


def test_game_stats_counts_changes_between_decision_steps():
    f = lambda mode, lean: {"fields": {"mode": mode, "lean": lean}}
    g = {"attacker_win": False, "decision_steps": 3,
         "steps": {"defender": [f("GUARD", "left"), f("GUARD", "right"), f("ENGAGE", "right")]},
         "cmd": {"defender": [[1, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [-1, 0]]},
         "traj": {"attacker": [[0.5, 0.9, 0, 0, 0]] * 7, "defender": [[0.5, 0.2 + 0.1 * i, 0, 0.1, 0] for i in range(7)]}}
    s = game_stats(g)
    assert s["mode_switch"] == 0.5 and s["lean_switch"] == 0.5 and s["lean_lr_flip"] == 0.5
    assert abs(s["turn"] - 90.0) < 1e-6 and abs(s["first_engage_dist"] - 0.3) < 1e-6 and not s["never_engage"]
    assert abs(s["min_dist"] - 0.1) < 1e-6
