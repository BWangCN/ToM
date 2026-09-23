import numpy as np

from sim2d.feint2.config import make_sim_env as make_env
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


# ---------------- HumanLikeDefender ----------------

from sim2d.feint2.defender import HumanLikeDefender  # noqa: E402

H_PARAMS = {'v_max': 5.733, 'omega_max': 30.0, 'delta_max': np.radians(85), 'L': 0.5}
GOAL_LINE = (900 - 70) * 24.0 / 900.0      # 22.13


def test_humanlike_hangs_back_ahead_of_attacker():
    d = HumanLikeDefender(H_PARAMS, reaction_delay_s=0.0)
    d.reset()
    # attacker far below: target is the hold line, not attacker + ahead
    d.step(_att(0.0, 11.5, -np.pi / 2, 0.0), _att(1.0, 2.4, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    assert d.mode == 'hang_back'
    np.testing.assert_allclose(d.target_xy, [1.0, GOAL_LINE - 8.6], atol=1e-6)
    # attacker closer: target rises to ahead_m in front of it (retreat), shadowing x
    d.step(_att(0.0, 13.5, -np.pi / 2, 0.0), _att(-2.0, 9.0, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    assert d.mode == 'hang_back'                 # d_ad = 4.9 > commit_dist 3.5
    np.testing.assert_allclose(d.target_xy, [-2.0, 13.6], atol=1e-6)
    # never past 1 m below the goal line
    d.step(_att(0.0, 20.0, -np.pi / 2, 0.0), _att(0.0, 19.5, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    assert d.mode == 'commit' or d.target_xy[1] <= GOAL_LINE - 1.0 + 1e-9


def test_humanlike_commits_and_holds_against_reversals():
    d = HumanLikeDefender(H_PARAMS, reaction_delay_s=0.0, commit_dist_m=3.5, hold_s=0.7, dt=0.05)
    d.reset()
    p_d = _att(0.0, 13.0, -np.pi / 2, 0.0)
    d.step(p_d, _att(0.0, 10.0, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    assert d.mode == 'commit'
    first_dir = np.arctan2(*(d.target_xy - p_d[:2])[::-1])
    # attacker now to the right, moving right: the wanted direction reverses (>=45 deg)
    for _ in range(10):
        d.step(p_d, _att(2.0, 10.8, 0.0, 5.0), GOAL_A, GOAL_B)
    held_dir = np.arctan2(*(d.target_xy - p_d[:2])[::-1])
    assert abs(held_dir - first_dir) < 1e-6                     # still the committed direction
    for _ in range(4):
        d.step(p_d, _att(2.0, 10.8, 0.0, 5.0), GOAL_A, GOAL_B)
    new_dir = np.arctan2(*(d.target_xy - p_d[:2])[::-1])
    assert abs(new_dir - first_dir) > np.radians(45)           # hold expired: reversal accepted
    # a small correction is accepted immediately
    d2 = HumanLikeDefender(H_PARAMS, reaction_delay_s=0.0, commit_dist_m=3.5, hold_s=0.7, dt=0.05)
    d2.reset()
    d2.step(p_d, _att(0.0, 10.0, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    d2.step(p_d, _att(0.4, 10.2, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    assert d2.target_xy[0] > 0.1


def test_humanlike_reaction_delay():
    d = HumanLikeDefender(H_PARAMS, reaction_delay_s=0.4, dt=0.05)   # 8 ticks
    d.reset()
    self_state = _att(0.0, 13.5, -np.pi / 2, 0.0)
    d.step(self_state, _att(0.0, 5.0, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    t0 = d.target_xy.copy()
    for _ in range(7):
        d.step(self_state, _att(4.0, 5.0, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    np.testing.assert_allclose(d.target_xy, t0)                # still the old x
    d.step(self_state, _att(4.0, 5.0, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    np.testing.assert_allclose(d.target_xy, t0)                # 8 ticks after the new state: still old
    d.step(self_state, _att(4.0, 5.0, np.pi / 2, 5.0), GOAL_A, GOAL_B)
    assert abs(d.target_xy[0] - 4.0) < 1e-6                     # 9th tick: sees it


# ---------------- goto_reversible ----------------

from sim2d.feint2.defender import goto_reversible  # noqa: E402
from sim2d.rules import wrap_pi  # noqa: E402
from sim2d.dynamics import step_dynamics  # noqa: E402


def test_goto_reversible_backs_up_to_a_target_behind():
    # facing -y, target 2 m behind (+y): reverse, do not U-turn
    v, w = goto_reversible(_att(0.0, 11.5, -np.pi / 2, 0.0), (0.0, 13.5), H_PARAMS)
    assert v < 0
    assert abs(w) < 1e-6
    # forward case unchanged
    v, w = goto_reversible(_att(0.0, 11.5, np.pi / 2, 0.0), (0.0, 13.5), H_PARAMS)
    assert v > 0


def test_humanlike_reaches_hold_line_without_looping():
    d = HumanLikeDefender(H_PARAMS, reaction_delay_s=0.0, dt=0.05)
    d.reset()
    st = np.array([0.0, 11.5, -np.pi / 2, 0.0, 0.0])
    att = _att(0.0, 2.4, np.pi / 2, 5.0)
    thetas = []
    for _ in range(12):                      # 0.6 s
        a = d.step(st, att, GOAL_A, GOAL_B)
        st = step_dynamics(st, a, H_PARAMS, 0.05)
        thetas.append(float(st[2]))
    assert d.mode == 'hang_back'
    assert st[1] > 13.0                      # got to the hold line (13.53) by backing up
    assert abs(st[0]) < 0.3                  # no lateral loop
    assert max(abs(wrap_pi(t + np.pi / 2)) for t in thetas) < np.radians(20)  # kept facing the attacker
