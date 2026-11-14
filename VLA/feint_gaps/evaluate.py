"""Zero-shot closed-loop evaluation on the `gaps` arena.

PYTHONPATH=VLA python -m feint_gaps.evaluate --policy cr2 --checkpoint VLA/outputs/cr2_stage2_credited/final \
    --split test_id --n 560 --out VLA/outputs/gaps/cr2_test_id.jsonl
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from feint_pi05.evaluate import _row, write_jsonl
from feint_sim.vla_env import honest_policy

from .env import GapsEnv


def make_policy(kind, checkpoint, n_action_steps, env):
    if kind == "honest":
        return honest_policy(env), (lambda: None), None
    if kind == "cr2":
        from feint_cr2.policy import load_policy
    elif kind == "pi05":
        from feint_pi05.policy import load_policy
    else:
        raise ValueError(kind)
    p = load_policy(checkpoint, n_action_steps=n_action_steps)
    return p.act, p.reset, p


def run(kind, checkpoint, split, n, start, n_action_steps, label, log_every=20):
    env = GapsEnv(split=split)
    act, reset, p = make_policy(kind, checkpoint, n_action_steps, env)
    rows, t0 = [], time.time()
    for i in range(start, start + n):
        obs = env.reset(i)
        reset()
        while not obs["done"]:
            obs = env.step(act(obs))
        r = _row(i, obs, label)
        r["layout"] = "gaps"
        rows.append(r)
        if (i - start + 1) % log_every == 0:
            w = sum(x["outcome"] == "win" for x in rows) / len(rows)
            print(f"[{label}] {i - start + 1}/{n} win {w:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if p is not None:
        print(f"nan {p.nan_count} no_marker {getattr(p, 'no_marker_count', 0)}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("honest", "pi05", "cr2"), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=560)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    label = a.label or f"gaps_{a.policy}"
    rows = run(a.policy, a.checkpoint, a.split, a.n, a.start, a.n_action_steps, label)
    write_jsonl(rows, a.out)
    w = sum(r["outcome"] == "win" for r in rows) / len(rows)
    outs = {}
    for r in rows:
        outs[r["outcome"]] = outs.get(r["outcome"], 0) + 1
    print(f"{a.split}[{a.start}:{a.start + a.n}] gaps/{a.policy}: win rate {w:.3f} {outs} -> {a.out}")


if __name__ == "__main__":
    main()
