import numpy as np

from sim2d.feint2.config import make_env
from sim2d.feint2.defender import InterceptDefender, intercept_point
from sim2d.feint2.rollout import run_batch, summarize
from sim2d.rules import StraightAttacker

GOAL_A = np.array([-8.0, 20.0])
GOAL_B = np.array([8.0, 20.0])
PARAMS = {'v_max': 2.0, 'omega_max': 1.2, 'delta_max': np.radians(25), 'L': 0.5}


def _att(x, y, theta, v):
    return np.array([x, y, theta, v, 0.0], dtype=float)


def test_intercept_point_equal_arrival_time():
    p_a = np.array([0.0, 2.0])
    v_a = 3.0 * np.array([8.0, 18.0]) / np.hypot(8.0, 18.0)
    p_d = np.array([0.0, 14.0])
    pt, t = intercept_point(p_a, v_a, p_d, 2.0)
    assert t > 0
    np.testing.assert_allclose(np.linalg.norm(pt - p_d), 2.0 * t, atol=1e-9)
    np.testing.assert_allclose(pt, p_a + v_a * t, atol=1e-9)


def test_intercept_point_none_when_attacker_runs_away():
    # attacker faster and moving directly away: unreachable
    assert intercept_point(np.array([0.0, 0.0]), np.array([0.0, 3.0]),
                           np.array([0.0, -5.0]), 2.0) is None


def test_intercept_mode_uses_closed_form_point():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.0)
    d.reset()
    self_state = _att(0.0, 14.0, -np.pi / 2, 0.0)
    th = np.arctan2(18.0, 8.0)
    d.step(self_state, _att(0.0, 2.0, th, 3.0), GOAL_A, GOAL_B)
    assert d.mode == 'intercept'
    assert d.last_target == 'B'
    v_a = 3.0 * np.array([np.cos(th), np.sin(th)])
    pt, _ = intercept_point(np.array([0.0, 2.0]), v_a, np.array([0.0, 14.0]), 2.0)
    np.testing.assert_allclose(d.target_xy, pt, atol=1e-9)


def test_block_fallback_stands_on_path():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.0, block_ahead_m=3.0)
    d.reset()
    # defender behind the attacker: no interception -> block on path to predicted goal (B)
    self_state = _att(0.0, 0.0, np.pi / 2, 0.0)
    th = np.arctan2(18.0, 8.0)
    d.step(self_state, _att(0.0, 2.0, th, 3.0), GOAL_A, GOAL_B)
    assert d.mode == 'block'
    u = np.array([np.cos(th), np.sin(th)])
    np.testing.assert_allclose(d.target_xy, np.array([0.0, 2.0]) + 3.0 * u, atol=1e-9)


def test_reaction_delay_uses_old_attacker_state():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.2, dt=0.05)  # 4 ticks
    d.reset()
    self_state = _att(0.0, 14.0, -np.pi / 2, 0.0)
    old = _att(0.0, 10.0, np.pi / 2, 3.0)
    new = _att(2.0, 11.0, np.pi / 2, 3.0)
    d.step(self_state, old, GOAL_A, GOAL_B)
    t_old = d.target_xy.copy()
    for _ in range(3):
        d.step(self_state, new, GOAL_A, GOAL_B)
    np.testing.assert_allclose(d.target_xy, t_old)          # still sees the old state
    d.step(self_state, new, GOAL_A, GOAL_B)
    d.step(self_state, new, GOAL_A, GOAL_B)
    assert np.linalg.norm(d.target_xy - t_old) > 0.5         # now sees the new state


def test_reset_clears_buffer():
    d = InterceptDefender(PARAMS, reaction_delay_s=0.2, dt=0.05)
    d.reset()
    self_state = _att(0.0, 14.0, -np.pi / 2, 0.0)
    d.step(self_state, _att(0.0, 10.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    t_old = d.target_xy.copy()
    d.reset()
    assert d.last_target is None
    d.step(self_state, _att(2.0, 11.0, np.pi / 2, 3.0), GOAL_A, GOAL_B)
    assert np.linalg.norm(d.target_xy - t_old) > 0.5


def test_straight_attacker_is_mostly_caught():
    # Ladder row 1: straight attacker vs InterceptDefender, attacker win <= 30 %.
    env = make_env(seed=0)
    eps = run_batch(env,
                    make_attacker=lambda: StraightAttacker(env.attacker_params),
                    make_defender=lambda: InterceptDefender(env.defender_params, dt=env.dt),
                    n_episodes=60, base_seed=1000)
    s = summarize(eps)
    assert s['attacker_win_rate'] <= 0.30, s
    assert s['outcomes'].get('collision', 0) > 0, s
