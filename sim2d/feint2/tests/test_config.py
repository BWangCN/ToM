import numpy as np

from sim2d.feint2.config import FEINT2_ENV_CFG, make_env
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
