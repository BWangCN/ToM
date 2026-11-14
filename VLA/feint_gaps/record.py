"""Record gaps-arena episodes (mp4 + reasoning json) with feint_cr2.record on top of GapsEnv.

PYTHONPATH=VLA python -m feint_gaps.record --policy cr2 --checkpoint VLA/outputs/cr2_stage2_credited/final \
    --indices 297 518 263 --out VLA/outputs/gaps/showcase
"""
from __future__ import annotations

import argparse
from pathlib import Path

from feint_cr2.record import make_policy, record

from .env import GapsEnv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("cr2", "pi05", "honest"), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--indices", type=int, nargs="+", required=True)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    act, reset, reasoning = make_policy(a.policy, a.checkpoint, a.n_action_steps)
    env = GapsEnv(split=a.split)
    for i in a.indices:
        record(a.policy, env, i, act, reset, reasoning, a.out, a.policy)


if __name__ == "__main__":
    main()
