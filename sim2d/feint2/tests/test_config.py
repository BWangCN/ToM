import numpy as np

from sim2d.feint2.config import FEINT2_ENV_CFG, make_sim_env as make_env
from sim2d.feint2.rollout import run_episode, run_batch, summarize
from sim2d.rules import StraightAttacker, L1Defender


def test_cfg_values():
    assert FEINT2_ENV_CFG['block_radius'] == 0.0
    assert FEINT2_ENV_CFG['max_episode_seconds'] == 30.0
    assert FEINT2_ENV_CFG['target_mode'] == 'random'


def test_make_env_has_600_steps_and_override():
    env = make_env(seed=0)
    assert env.max_steps == 600
    env2 = make_env(seed=0, max_episode_seconds=12.0)
    assert env2.max_steps == 240


def test_block_rule_is_dead_with_zero_radius():
    # L1 camps at a goal but never touches the attacker, so with the block
    # rule off a straight attacker must always win. Original spawn heading
    # (+y) so L1 does not U-turn through the attacker's path.
    env = make_env(seed=0, defender_faces_attacker=False)
    eps = run_batch(env,
                    make_attacker=lambda: StraightAttacker(env.attacker_params),
                    make_defender=lambda: L1Defender(env.defender_params),
                    n_episodes=20, base_seed=0)
    s = summarize(eps)
    assert s['n_episodes'] == 20
    assert not any(k.startswith('blocked') for k in s['outcomes'])
    assert s['attacker_win_rate'] == 1.0


def test_run_episode_shapes():
    env = make_env(seed=0)
    ep = run_episode(env, StraightAttacker(env.attacker_params),
                     L1Defender(env.defender_params), seed=3)
    n = ep['info']['t_steps']
    assert ep['attacker'].shape == (n + 1, 5)
    assert ep['defender'].shape == (n + 1, 5)
    assert len(ep['phases']) == n
    assert ep['assigned_target'] in ('A', 'B')
    np.testing.assert_allclose(ep['true_goal'],
                               ep['goal_A'] if ep['assigned_target'] == 'A' else ep['goal_B'])


def test_defender_spawns_facing_attacker():
    env = make_env(seed=0)
    for s in range(5):
        env.reset(seed=s)
        theta = float(env.defender_state[2])
        assert abs(theta + np.pi / 2) < np.radians(10) + 1e-6, theta
        np.testing.assert_allclose(env.history['defender'][0], env.defender_state)
    env2 = make_env(seed=0, defender_faces_attacker=False)
    env2.reset(seed=0)
    assert abs(float(env2.defender_state[2]) - np.pi / 2) < np.radians(10) + 1e-6


# ---------------- human-study matched env ----------------

def test_human_env_geometry_and_speeds():
    from sim2d.feint2.config import make_human_env
    env = make_human_env(seed=0)
    assert env.max_steps == 600
    assert abs(env.attacker_params['v_max'] - 200 * 24 / 900) < 1e-9
    assert abs(env.defender_params['v_max'] - 215 * 24 / 900) < 1e-9
    assert env.defender_params['v_max'] > env.attacker_params['v_max']
    assert abs(env.collision_radius - 26 * 24 / 900) < 1e-9
    assert abs(env.arena_x_half - 8.0) < 1e-9
    np.testing.assert_allclose(env.goal_A, [-4.8, (900 - 70) * 24 / 900], atol=1e-6)
    env.reset(seed=1)
    assert abs(float(env.attacker_state[1]) - 2.4) < 0.5 + 1e-6
    assert abs(float(env.defender_state[1]) - 11.472) < 0.5 + 1e-6


def test_human_env_decoy_is_free_and_goal_is_rect():
    from sim2d.feint2.config import make_human_env
    env = make_human_env(seed=0, spawn_xy_noise=0.0)
    env.reset(seed=0)
    env.assigned_target = 'B'
    decoy = env.goal_A
    # attacker teleported into the decoy rectangle: no termination
    env.attacker_state[:2] = decoy + np.array([0.5, 0.3])
    env.defender_state[:2] = np.array([0.0, 5.0])
    done, _, info = env._check_termination()
    assert not done, info
    # just outside the real goal's rectangle laterally (2.2 m > half_w 2.13): no win
    env.attacker_state[:2] = env.goal_B + np.array([2.2, 0.0])
    done, _, info = env._check_termination()
    assert not done
    # inside the real goal's rectangle: win
    env.attacker_state[:2] = env.goal_B + np.array([2.0, -1.0])
    done, _, info = env._check_termination()
    assert done and info['winner'] == 'attacker' and info['outcome'] == 'won_at_B'
    # catch still works
    env.attacker_state[:2] = np.array([0.0, 8.0])
    env.defender_state[:2] = np.array([0.0, 8.6])
    done, _, info = env._check_termination()
    assert done and info['outcome'] == 'collision'


def test_sim_env_unchanged_by_new_keys():
    # default cfg: wrong goal is still a loss, goal is still a circle
    env = make_env(seed=0, spawn_xy_noise=0.0)
    env.reset(seed=0)
    env.assigned_target = 'B'
    env.attacker_state[:2] = env.goal_A
    env.defender_state[:2] = np.array([0.0, 5.0])
    done, _, info = env._check_termination()
    assert done and info['outcome'] == 'wrong_goal_A'


def test_holonomic_params_turn_in_one_tick():
    from sim2d.feint2.config import make_human_env
    from sim2d.dynamics import step_dynamics
    env = make_human_env(seed=0)
    s = np.array([0.0, 5.0, np.pi / 2, 0.0, 0.0], dtype=np.float32)
    s2 = step_dynamics(s, (1.0, 1.0), env.attacker_params, env.dt)
    assert float(s2[2]) - np.pi / 2 > np.radians(80)     # 30 rad/s * 0.05 s = 86 deg


def test_make_env_is_the_human_arena():
    from sim2d.feint2.config import make_env as default_env, make_human_env, DEFAULT_FEINT_CFG, HUMAN_FEINT_CFG
    assert make_human_env is default_env
    env = default_env(seed=0)
    assert env.defender_params['v_max'] > env.attacker_params['v_max']
    assert DEFAULT_FEINT_CFG is HUMAN_FEINT_CFG
