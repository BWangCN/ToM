import numpy as np

from sim2d.feint2.attacker import FeintConfig, TwoLayerFeintAttacker
from sim2d.feint2.config import make_sim_env as make_env
from sim2d.feint2.defender import InterceptDefender
from sim2d.feint2.detectors import is_juke
from sim2d.feint2.rollout import run_batch, summarize

A_PARAMS = {'v_max': 3.0, 'omega_max': 1.2, 'delta_max': np.radians(35), 'L': 0.5}
GOAL_A = np.array([-8.0, 20.0])
GOAL_B = np.array([8.0, 20.0])
DT = 0.05


def _st(x, y, theta, v=0.0):
    return np.array([x, y, theta, v, 0.0], dtype=float)


def _cfg(**kw):
    base = dict(jitter=0.0, p_no_goal_feint=1.0, juke_enabled=True)
    base.update(kw)
    return FeintConfig(**base)


def _cfg_jab(**kw):
    """Legacy brake+jab+cut mechanics (off by default, kept as knobs)."""
    return _cfg(brake_duration_s=0.2, brake_speed=1.5, jab_angle_deg=30.0,
                jab_duration_s=0.3, cut_speed=2.0, cut_lateral_m=1.5, cut_max_s=1.0, **kw)


def _make(cfg=None, target='B'):
    att = TwoLayerFeintAttacker(A_PARAMS, cfg=cfg or _cfg(), dt=DT, max_episode_seconds=30.0,
                                rng=np.random.default_rng(0))
    att.reset(assigned_target=target)
    return att


def test_no_trigger_without_closing():
    att = _make()
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'      # first tick: closing == 0


def test_trigger_and_side_selection():
    att = _make(_cfg_jab(), target='B')
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.4, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'brake' and att.phase == 'brake'
    assert att.juke_count == 1
    # defender has no lateral velocity -> side from true goal B (right) -> cut right, jab left
    assert att.cut_side == -1 and att.jab_side == 1
    assert att.goal_state == 'commit'


def test_side_opposes_defender_lateral_velocity():
    att = _make(_cfg_jab(), target='B')
    # defender moving to the attacker's LEFT (-x) while approaching -> cut right
    th = np.arctan2(-1.0, -1.0)
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, th, 3.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(-0.07, 13.43, th, 3.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'brake'
    assert att.cut_side == -1
    # mirror: defender moving to the attacker's RIGHT -> cut left
    att2 = _make(_cfg_jab(), target='A')
    th2 = np.arctan2(-1.0, 1.0)
    att2.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, th2, 3.0), GOAL_A, GOAL_B)
    att2.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0.07, 13.43, th2, 3.0), GOAL_A, GOAL_B)
    assert att2.cut_side == 1


def test_no_trigger_outside_cone_or_range():
    att = _make()
    # defender behind the attacker
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 7, np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 7.2, np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'
    att = _make()
    # defender too far (6 m)
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 16, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 15.9, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'


def test_phase_sequence_and_timing():
    att = _make(_cfg_jab())
    d0 = _st(0, 13.5, -np.pi / 2, 2.0)
    att.step(_st(0, 10, np.pi / 2, 3.0), d0, GOAL_A, GOAL_B)
    seen = []
    s = _st(0, 10.15, np.pi / 2, 3.0)
    d = _st(0, 13.4, -np.pi / 2, 2.0)
    for _ in range(80):
        v, w = att.step(s, d, GOAL_A, GOAL_B)
        seen.append(att.juke_state)
        # crude kinematic update so the cut can complete
        s = s.copy()
        s[2] += w * 1.2 * DT
        s[0] += v * 3.0 * np.cos(s[2]) * DT
        s[1] += v * 3.0 * np.sin(s[2]) * DT
        s[3] = v * 3.0
    order = [p for i, p in enumerate(seen) if i == 0 or p != seen[i - 1]]
    assert order[:5] == ['brake', 'jab', 'cut', 'recover', 'idle'], order
    assert seen.count('brake') == 4          # 0.20 s
    assert seen.count('jab') == 6            # 0.30 s
    assert seen.count('recover') == 10       # 0.50 s
    assert att.juke_count == 1


def test_jab_turns_left_then_cut_turns_right():
    att = _make(_cfg_jab(), target='B')
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    s = _st(0, 10.15, np.pi / 2, 3.0)
    d = _st(0, 13.4, -np.pi / 2, 2.0)
    omegas = {}
    for _ in range(4 + 6 + 3):
        v, w = att.step(s, d, GOAL_A, GOAL_B)
        omegas.setdefault(att.juke_state, []).append(w)
    assert omegas['jab'][-1] > 0.0          # turning left during jab
    assert omegas['cut'][-1] < omegas['jab'][-1]   # reversing toward the right


def test_wide_cut_default_sequence_and_pass_condition():
    # default: no brake, no jab -> straight into 'cut' on the trigger tick,
    # cut held until the defender is behind (bearing > cut_pass_deg), then recover.
    att = _make(target='B')
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.4, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'cut' and att.phase == 'cut'
    assert att.cut_side == -1                      # true goal B is to the right
    # defender still ahead -> keep cutting
    for _ in range(5):
        att.step(_st(0.5, 10.5, np.pi / 4, 3.0), _st(0, 13.0, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'cut'
    # defender now behind the attacker (bearing ~180 deg) -> recover
    att.step(_st(3.0, 12.0, np.pi / 4, 3.0), _st(0, 9.0, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'recover'
    for _ in range(10):
        att.step(_st(3.0, 12.0, np.pi / 4, 3.0), _st(0, 9.0, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle' and att.juke_count == 1


def test_no_juke_right_after_goal_switch():
    cfg = _cfg(p_no_goal_feint=0.0, d_switch=6.0, juke_after_switch_s=1.5,
               shape_bias_min=1.0, shape_bias_max=1.0)
    att = _make(cfg, target='B')
    # shaping, then distance trigger -> switch
    att.step(_st(0, 2, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 8.5, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.goal_state == 'switch'
    # defender now inside the juke window and closing, but the switch is fresh
    att.step(_st(0, 10.0, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.4, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'
    att2 = _make(_cfg(p_no_goal_feint=0.0, d_switch=6.0, juke_after_switch_s=0.0,
                      shape_bias_min=1.0, shape_bias_max=1.0), target='B')
    att2.step(_st(0, 2, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att2.step(_st(0, 8.5, np.pi / 2, 3.0), _st(0, 14, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att2.step(_st(0, 10.0, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    att2.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.4, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att2.juke_state == 'cut'


def test_cooldown_and_max_jukes():
    att = _make(_cfg_jab(max_jukes=1))
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    s = _st(0, 10.15, np.pi / 2, 3.0)
    d = _st(0, 13.4, -np.pi / 2, 2.0)
    for _ in range(60):
        att.step(s, d, GOAL_A, GOAL_B)
    assert att.juke_state == 'idle' and att.juke_count == 1
    # window still open but max_jukes reached -> no second juke
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.3, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_state == 'idle'


def test_juke_only_beats_straight_vs_intercept():
    # Ladder row 3: juke only, goal feint disabled.
    env = make_env(seed=0)
    eps = run_batch(env,
                    make_attacker=lambda: TwoLayerFeintAttacker(
                        env.attacker_params,
                        cfg=FeintConfig(goal_feint_enabled=False, juke_enabled=True),
                        dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                        rng=np.random.default_rng(0)),
                    make_defender=lambda: InterceptDefender(env.defender_params, dt=env.dt),
                    n_episodes=60, base_seed=3000)
    s = summarize(eps)
    juke_rate = np.mean([is_juke(e['attacker'], e['defender'], e['dt'])[0] for e in eps])
    print(s, 'juke_rate', juke_rate)
    assert juke_rate >= 0.5
    assert s['attacker_win_rate'] > 0.30


def test_no_juke_when_path_is_already_clear():
    """Defender inside the range/cone but too far to the side to intercept the
    straight run to the goal: with juke_skip_if_clear the attacker keeps going."""
    goal_near = np.array([0.0, 22.0])
    a0 = _st(0, 20, np.pi / 2, 3.0)            # 2 m from the goal, running at it
    d0 = _st(2.0, 23.0, -np.pi / 2, 3.0)       # ahead-right, 3.6 m away, 34 deg off the nose, charging
    # at equal speed the defender needs 0.72 s to reach the run line, we need 0.67 s: clear
    att = _make(_cfg(juke_skip_if_clear=True))
    att.prev_d_ad = 4.0                         # closing
    att.step(a0, d0, GOAL_A, goal_near)
    att.prev_d_ad = 3.9
    att.step(a0, d0, GOAL_A, goal_near)
    assert att.juke_count == 0
    att2 = _make(_cfg(juke_skip_if_clear=False))
    att2.prev_d_ad = 4.0
    att2.step(a0, d0, GOAL_A, goal_near)
    att2.prev_d_ad = 3.9
    att2.step(a0, d0, GOAL_A, goal_near)
    assert att2.juke_count == 1


def test_no_juke_against_a_waiting_defender():
    """Same geometry as the trigger test but the defender stands still: no juke.
    Once it charges (moves toward us at >= 0.5 v_max) the juke fires."""
    att = _make(_cfg_jab(), target='B')
    att.step(_st(0, 10, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    att.step(_st(0, 10.15, np.pi / 2, 3.0), _st(0, 13.5, -np.pi / 2, 0.0), GOAL_A, GOAL_B)
    assert att.juke_count == 0
    att.step(_st(0, 10.3, np.pi / 2, 3.0), _st(0, 13.4, -np.pi / 2, 2.0), GOAL_A, GOAL_B)
    assert att.juke_count == 1
