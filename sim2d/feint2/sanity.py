"""Sanity ladder + parameter sweeps for the two-layer feint attacker.

    python -m sim2d.feint2.sanity --rows all --episodes 200
    python -m sim2d.feint2.sanity --rows none --sweep all --episodes 100
    python -m sim2d.feint2.sanity --env human --rows all --episodes 200

Rows (spec §7.2):
  1 StraightAttacker            vs InterceptDefender   expect attacker win <= 30 %
  2 goal feint only             vs InterceptDefender   expect win > row 1, feint_rate >= 0.7
  3 juke only                   vs InterceptDefender   expect win > row 1, juke_rate >= 0.5
  4 both                        vs InterceptDefender   expect win >= rows 2 and 3
  5 both                        vs L1 / L2rule         cross-play, no threshold
Writes JSON to --out (default logs/feint2/sanity_results.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import StraightAttacker, L1Defender, L2RuleDefender  # noqa: E402
from sim2d.feint2.config import LOG_DIR, ENV_FACTORIES, FEINT_CFG_OVERRIDES, make_env  # noqa: E402
from sim2d.feint2.attacker import FeintConfig, TwoLayerFeintAttacker  # noqa: E402
from sim2d.feint2.defender import InterceptDefender, HumanLikeDefender  # noqa: E402
from sim2d.feint2.detectors import episode_metrics  # noqa: E402
from sim2d.feint2.rollout import run_batch, summarize  # noqa: E402


def evaluate(env, make_attacker: Callable, make_defender: Callable,
             n_episodes: int, base_seed: int = 0) -> Dict:
    eps = run_batch(env, make_attacker, make_defender, n_episodes, base_seed)
    metrics = [episode_metrics(e) for e in eps]
    out = summarize(eps)
    wins = np.array([m['winner'] == 'attacker' for m in metrics], dtype=bool)
    feints = np.array([m['is_feint'] for m in metrics], dtype=bool)
    jukes = np.array([m['is_juke'] for m in metrics], dtype=bool)
    out.update({
        'feint_rate': float(feints.mean()) if len(feints) else 0.0,
        'juke_rate': float(jukes.mean()) if len(jukes) else 0.0,
        'mean_feint_strength': float(np.mean([m['feint_strength'] for m in metrics])),
        'mean_min_d_ad': float(np.mean([m['min_d_ad'] for m in metrics])),
        'win_given_feint': float(wins[feints].mean()) if feints.any() else None,
        'win_given_juke': float(wins[jukes].mean()) if jukes.any() else None,
    })
    return out


_ENV_NAME = 'sim'     # set by main(--env); selects env factory + FeintConfig overrides


def _att(cfg_kwargs: Dict, seed: int = 0):
    def make(env):
        kw = dict(FEINT_CFG_OVERRIDES[_ENV_NAME])
        kw.update(cfg_kwargs)
        return TwoLayerFeintAttacker(env.attacker_params, cfg=FeintConfig(**kw),
                                     dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                                     rng=np.random.default_rng(seed))
    return make


DEFENDERS = {
    'intercept': lambda env: InterceptDefender(env.defender_params, dt=env.dt),
    'intercept_d04': lambda env: InterceptDefender(env.defender_params, dt=env.dt, reaction_delay_s=0.4),
    'humanlike': lambda env: HumanLikeDefender(env.defender_params, dt=env.dt,
                                               goal_line_y=float(env.goal_A[1])),
}
_DEF_NAME = 'intercept'


def _intercept(env):
    return DEFENDERS[_DEF_NAME](env)


LADDER = [
    ('row1_straight_vs_defender',
     lambda env: StraightAttacker(env.attacker_params), _intercept,
     'expect attacker_win <= 0.30'),
    ('row2_goalfeint_vs_defender',
     _att(dict(juke_enabled=False, p_no_goal_feint=0.0)), _intercept,
     'expect win > row1 and feint_rate >= 0.70'),
    ('row3_motionfeint_vs_defender',
     _att(dict(goal_feint_enabled=False)), _intercept,
     'expect win > row1 and juke_rate >= 0.50'),
    ('row4_both_vs_defender',
     _att(dict()), _intercept,
     'expect win >= row2 and >= row3'),
    ('row5a_both_vs_L1',
     _att(dict()), lambda env: L1Defender(env.defender_params, horizon_s=1.5, switch_dwell=6),
     'cross-play, no threshold'),
    ('row5b_both_vs_L2rule',
     _att(dict()), lambda env: L2RuleDefender(env.defender_params),
     'cross-play, no threshold'),
]

SWEEPS = {
    'y_switch': ('y_switch_max', [8.0, 10.0, 12.0, 14.0]),
    'd_switch': ('d_switch', [3.0, 4.5, 6.0, 7.5, 9.0]),
    'juke_d': ('juke_d_max', [3.5, 4.5, 5.5]),
    'brake': ('brake_speed', [1.0, 1.5, 2.0, 3.0]),
    'cut_lateral': ('cut_lateral_m', [1.5, 3.0, 4.5, 6.0, 8.0]),
}
# isolate each layer: goal-feint sweeps run with the juke off, juke sweeps
# with the goal feint off (otherwise the goal feint wins and masks the knob).
_GOAL_ONLY = dict(juke_enabled=False, p_no_goal_feint=0.0)
_JUKE_ONLY = dict(goal_feint_enabled=False)
SWEEP_EXTRA = {
    'y_switch': _GOAL_ONLY,
    'd_switch': _GOAL_ONLY,
    'juke_d': _JUKE_ONLY,
    'brake': dict(_JUKE_ONLY, brake_duration_s=0.2),   # brake phase on, speed swept
    'cut_lateral': _JUKE_ONLY,
}


def run_ladder(rows: List[int], n_episodes: int, seed: int) -> Dict:
    results = {}
    for idx, (name, mk_att, mk_def, note) in enumerate(LADDER, start=1):
        if idx not in rows and not (idx >= 5 and 5 in rows):
            continue
        env = ENV_FACTORIES[_ENV_NAME](seed=seed)
        print(f"\n=== {name} ===  ({note})")
        r = evaluate(env, lambda: mk_att(env), lambda: mk_def(env), n_episodes, seed)
        print(f"  attacker_win = {r['attacker_win_rate']:.2%}  feint_rate = {r['feint_rate']:.2%}  "
              f"juke_rate = {r['juke_rate']:.2%}  min_d_ad = {r['mean_min_d_ad']:.2f}")
        print(f"  outcomes = {r['outcomes']}")
        results[name] = r
    return results


def run_sweeps(which: List[str], n_episodes: int, seed: int) -> Dict:
    results = {}
    for key in which:
        param, values = SWEEPS[key]
        extra = SWEEP_EXTRA.get(key, {})
        rows = []
        print(f"\n=== sweep {key}: {param} in {values}  extra={extra} ===")
        for v in values:
            env = ENV_FACTORIES[_ENV_NAME](seed=seed)
            mk = _att({param: v, **extra})
            r = evaluate(env, lambda: mk(env), lambda: _intercept(env), n_episodes, seed)
            rows.append({param: v, 'attacker_win': r['attacker_win_rate'],
                         'feint_rate': r['feint_rate'], 'juke_rate': r['juke_rate'],
                         'mean_min_d_ad': r['mean_min_d_ad'], 'outcomes': r['outcomes']})
            print(f"  {param}={v:<5} win={r['attacker_win_rate']:.2%}  feint={r['feint_rate']:.2%}  "
                  f"juke={r['juke_rate']:.2%}")
        results[f'sweep_{key}'] = rows
    return results


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='all', help="'all', 'none', or comma list e.g. 1,2,4")
    ap.add_argument('--sweep', default='none', choices=['none', 'all', *SWEEPS.keys()])
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--env', default='sim', choices=list(ENV_FACTORIES),
                    help="'sim' = ToM sim2d params (attacker faster); "
                         "'human' = tom-human-study params (defender faster, holonomic)")
    ap.add_argument('--defender', default='intercept', choices=list(DEFENDERS),
                    help="test defender for rows 1-4 and sweeps: ideal interceptor (0.2 s delay), "
                         "interceptor with the human 0.4 s delay, or the behaviour-fitted HumanLikeDefender")
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    global _ENV_NAME, _DEF_NAME
    _ENV_NAME = args.env
    _DEF_NAME = args.defender
    if args.out is None:
        args.out = str(LOG_DIR / f'sanity_results_{args.env}_{args.defender}.json')

    if args.rows == 'all':
        rows = [1, 2, 3, 4, 5]
    elif args.rows == 'none':
        rows = []
    else:
        rows = [int(x) for x in args.rows.split(',') if x]
    sweeps = list(SWEEPS) if args.sweep == 'all' else ([] if args.sweep == 'none' else [args.sweep])

    results = {}
    results.update(run_ladder(rows, args.episodes, args.seed))
    results.update(run_sweeps(sweeps, args.episodes, args.seed))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out}")
    return results


if __name__ == '__main__':
    main()
