"""Record defender episodes (mp4 + per-step defender reasoning) with feint_cr2.record on top of DefenderEnv.

PYTHONPATH=VLA python -m feint_def.record --policy cr2 --checkpoint VLA/outputs/cr2def_stage2_all/final \
    --indices 211 263 518 --out VLA/outputs/cr2def/showcase
PYTHONPATH=VLA python -m feint_def.record --policy scripted --indices 211 263 518 --out VLA/outputs/cr2def/showcase
"""
from __future__ import annotations

import argparse
from pathlib import Path

from feint_cr2.record import record

from .env import DefenderEnv, scripted_policy


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("cr2", "scripted"), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--indices", type=int, nargs="+", required=True)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    env = DefenderEnv(split=a.split)
    label = "cr2def" if a.policy == "cr2" else "scripteddef"
    if a.policy == "cr2":
        from feint_cr2.policy import load_policy
        p = load_policy(a.checkpoint, n_action_steps=a.n_action_steps)
        act, reset, reasoning = p.act, p.reset, (lambda: p.last_reasoning)
    else:
        act, reset, reasoning = scripted_policy(env), None, None
    for i in a.indices:
        record(a.policy, env, i, act, reset, reasoning, a.out, label)


if __name__ == "__main__":
    main()
