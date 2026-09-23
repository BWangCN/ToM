"""Episode rollout helpers shared by sanity, video and tests."""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List

import numpy as np


def run_episode(env, attacker, defender, seed: int) -> Dict:
    env.set_defender(defender)
    env.reset(seed=seed)
    attacker.reset(assigned_target=env.assigned_target)
    defender.reset()

    phases: List[str] = []
    done = False
    info: Dict = {}
    while not done:
        action = attacker.step(env.attacker_state, env.defender_state,
                               env.goal_A, env.goal_B)
        phases.append(str(getattr(attacker, 'phase', '')))
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    true_goal = env.goal_A if env.assigned_target == 'A' else env.goal_B
    return {
        'info': dict(info),
        'attacker': np.array(env.history['attacker'], dtype=float),
        'defender': np.array(env.history['defender'], dtype=float),
        'phases': phases,
        'assigned_target': env.assigned_target,
        'goal_A': np.array(env.goal_A, dtype=float),
        'goal_B': np.array(env.goal_B, dtype=float),
        'true_goal': np.array(true_goal, dtype=float),
        'dt': float(env.dt),
        'seed': int(seed),
    }


def run_batch(env, make_attacker: Callable, make_defender: Callable,
              n_episodes: int, base_seed: int = 0) -> List[Dict]:
    attacker = make_attacker()
    defender = make_defender()
    return [run_episode(env, attacker, defender, seed=base_seed + i)
            for i in range(n_episodes)]


def summarize(episodes: List[Dict]) -> Dict:
    n = len(episodes)
    outcomes = defaultdict(int)
    winners = defaultdict(int)
    steps = []
    for ep in episodes:
        outcomes[ep['info'].get('outcome', 'unknown')] += 1
        winners[ep['info'].get('winner', 'unknown')] += 1
        steps.append(ep['info'].get('t_steps', len(ep['phases'])))
    return {
        'n_episodes': n,
        'attacker_win_rate': winners.get('attacker', 0) / max(n, 1),
        'defender_win_rate': winners.get('defender', 0) / max(n, 1),
        'outcomes': dict(outcomes),
        'mean_ep_steps': float(np.mean(steps)) if steps else 0.0,
    }
