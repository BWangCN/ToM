import numpy as np

from sim2d.feint2.attacker import (FeintConfig, MotionSmoother, TwoLayerFeintAttacker,
                                   compute_signals)
from sim2d.feint2.config import make_sim_env as make_env
from sim2d.feint2.defender import InterceptDefender
from sim2d.feint2.detectors import is_feint
from sim2d.feint2.rollout import run_batch, summarize

A_PARAMS = {'v_max': 3.0, 'omega_max': 1.2, 'delta_max': np.radians(35), 'L': 0.5}
GOAL_A = np.array([-8.0, 20.0])
GOAL_B = np.array([8.0, 20.0])
DT = 0.05


def _st(x, y, theta, v=0.0):
    return np.array([x, y, theta, v, 0.0], dtype=float)


def _cfg(**kw):
    base = dict(jitter=0.0, p_no_goal_feint=0.0, juke_enabled=False,
                shape_bias_min=1.0, shape_bias_max=1.0)
    base.update(kw)
    return FeintConfig(**base)


# ---------------- signals ----------------

def test_commit_d_symmetric_defender_moving_to_fake():
    # defender at (0,14) moving straight at fake goal A: cos_sim=1, distance term 0
    th = np.arctan2(6.0, -8.0)
    sig = compute_signals(_st(0, 2, np.pi / 2, 3.0), _st(0, 14, th, 2.0),
                          GOAL_B, GOAL_A, t=0.0, max_episode_seconds=30.0,
                          v_max=3.0, prev_d_ad=None, dt=DT, t_need_factor=1.15)
    assert abs(sig['commit_d'] - 0.5) < 1e-6
    assert abs(sig['d_ad'] - 12.0) < 1e-9
    assert sig['closing'] == 0.0
    assert abs(sig['bearing_d']) < 1e-9
    assert abs(sig['t_need'] - np.hypot(8, 18) / 3.0 * 1.15) < 1e-9
    assert sig['t_remain'] == 30.0


def test_commit_d_full_when_defender_near_fake():
    th = np.arctan2(2.0, -2.0)
    sig = compute_signals(_st(0, 2, np.pi / 2, 3.0), _st(-6, 18, th, 2.0),
                          GOAL_B, GOAL_A, t=1.0, max_episode_seconds=30.0,
                          v_max=3.0, prev_d_ad=None, dt=DT, t_need_factor=1.15)
    assert abs(sig['commit_d'] - 1.0) < 1e-6


def test_closing_positive_when_approaching():
    sig = compute_signals(_st(0, 10, np.pi / 2, 3.0), _st(0, 13, -np.pi / 2, 2.0),
                          GOAL_B, GOAL_A, t=1.0, max_episode_seconds=30.0,
                          v_max=3.0, prev_d_ad=3.25, dt=DT, t_need_factor=1.15)
    assert abs(sig['closing'] - 0.25 / DT) < 1e-9


# ---------------- smoother ----------------

def test_smoother_rate_limits_heading_target():
    sm = MotionSmoother(A_PARAMS, _cfg(heading_rate_max_deg=150.0, tau_v=0.0, tau_omega=0.0), DT)
    sm.reset(theta0=0.0)
    v, w = sm.step(theta=0.0, theta_target=np.pi / 2, v_target=3.0)
    assert abs(sm.theta_cmd - np.radians(7.5)) < 1e-9
    assert 0.0 < w <= 1.0
    assert 0.0 < v <= 1.0


def test_smoother_slows_in_turns_and_lags():
    # no heading-rate limit here so the target jumps and omega saturates
    sm = MotionSmoother(A_PARAMS, _cfg(tau_v=0.15, tau_omega=0.10, heading_rate_max_deg=1e6), DT)
    sm.reset(theta0=0.0)
    # large heading error -> omega saturates -> v_des = 3*(1-0.5) = 1.5 ; lag -> 1/3 of that
    v, w = sm.step(theta=0.0, theta_target=0.9 * np.pi, v_target=3.0)
    assert abs(v * 3.0 - 1.5 * (DT / 0.15)) < 1e-9
    assert w > 0.0
    for _ in range(200):
        v, w = sm.step(theta=0.0, theta_target=0.0, v_target=3.0)
    assert abs(v - 1.0) < 1e-3 and abs(w) < 1e-3


# ---------------- goal feint FSM ----------------

def test_shape_heads_to_fake_goal():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(), dt=DT, max_episode_seconds=30.0,
                                rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    assert att.true == 'B' and att.fake == 'A'
    assert att.goal_feint_used is True
    v, w = att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'shape'
    assert w > 0.0          # fake goal A is to the left (+omega)


def test_switch_on_commit_d():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(commit_thresh=0.7), dt=DT,
                                max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'shape'
    # defender now deep on the fake side, driving at A -> commit_d = 1.0
    th = np.arctan2(2.0, -2.0)
    att.step(_st(-1, 4, np.pi / 2, 3.0), _st(-6, 18, th, 2.0), GOAL_A, GOAL_B)
    assert att.phase == 'switch'
    for _ in range(int(0.5 / DT)):
        att.step(_st(-1, 4, np.pi / 2, 3.0), _st(-6, 18, th, 2.0), GOAL_A, GOAL_B)
    assert att.phase == 'commit'


def test_switch_on_distance():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(d_switch=6.0, t_shape_max=100.0, y_switch_max=100.0),
                                dt=DT, max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='A')
    att.step(_st(0, 7.5, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'shape'                       # d_ad = 6.5
    att.step(_st(0, 8.1, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'switch'                      # d_ad = 5.9


def test_switch_on_y_threshold():
    # defender far away and stationary so neither distance nor commit_d fire
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(y_switch_max=11.0, t_shape_max=100.0),
                                dt=DT, max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='A')
    far = _st(8, 22, -np.pi / 2, 0.0)
    att.step(_st(0, 10.9, np.pi / 2, 3.0), far, GOAL_A, GOAL_B)
    assert att.phase == 'shape'
    att.step(_st(0, 11.1, np.pi / 2, 3.0), far, GOAL_A, GOAL_B)
    assert att.phase == 'switch'


def test_switch_on_shape_timeout():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(t_shape_max=0.2, y_switch_max=100.0),
                                dt=DT, max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='A')
    phases = []
    for _ in range(6):
        att.step(_st(0, 2, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
        phases.append(att.phase)
    assert phases[0] == 'shape' and 'switch' in phases


def test_safety_abort_goes_straight():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(), dt=DT, max_episode_seconds=5.0,
                                rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'straight' and att.deception_off is True


def test_p_no_goal_feint_skips_shape():
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=_cfg(p_no_goal_feint=1.0), dt=DT,
                                max_episode_seconds=30.0, rng=np.random.default_rng(0))
    att.reset(assigned_target='B')
    assert att.goal_feint_used is False
    att.step(_st(0, 2, np.pi / 2, 0.0), _st(0, 14, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.phase == 'commit'


def test_jitter_samples_within_bounds():
    cfg = FeintConfig(jitter=0.2, juke_enabled=False)
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=cfg, dt=DT, rng=np.random.default_rng(1))
    for _ in range(50):
        att.reset(assigned_target='A')
        assert 0.8 * cfg.y_switch_max <= att.p['y_switch_max'] <= 1.2 * cfg.y_switch_max
        assert 0.8 * cfg.d_switch <= att.p['d_switch'] <= 1.2 * cfg.d_switch
        assert cfg.shape_bias_min <= att.p['shape_bias'] <= cfg.shape_bias_max
        assert att.p['juke_d_min'] <= att.p['juke_d_max'] - 0.5


def test_goal_feint_only_beats_straight_vs_intercept():
    # Ladder row 2: goal feint only, juke disabled.
    env = make_env(seed=0)
    eps = run_batch(env,
                    make_attacker=lambda: TwoLayerFeintAttacker(
                        env.attacker_params, cfg=FeintConfig(juke_enabled=False, p_no_goal_feint=0.0),
                        dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                        rng=np.random.default_rng(0)),
                    make_defender=lambda: InterceptDefender(env.defender_params, dt=env.dt),
                    n_episodes=60, base_seed=2000)
    s = summarize(eps)
    feint_rate = np.mean([is_feint(e['attacker'], e['goal_A'], e['goal_B'])[0] for e in eps])
    print(s, 'feint_rate', feint_rate)
    assert feint_rate >= 0.5
    assert s['attacker_win_rate'] > 0.30
