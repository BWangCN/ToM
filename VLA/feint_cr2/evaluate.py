"""Closed-loop evaluation of a feint_cr2 checkpoint (thin wrapper over feint_pi05.evaluate).

python -m feint_cr2.evaluate --checkpoint VLA/outputs/cr2_stage2_credited/final --split test_id --start 0 --n 280 \
       --out VLA/outputs/cr2_stage2_credited/eval_test_id_0.jsonl
"""
from __future__ import annotations

import argparse

from feint_pi05.evaluate import run, write_jsonl
from .policy import load_policy


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=560)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    p = load_policy(a.checkpoint, n_action_steps=a.n_action_steps, temperature=a.temperature)
    label = a.label or f"cr2:k{a.n_action_steps}"
    rows = run(p.act, a.split, a.n, a.start, label=label, reset_fn=p.reset)
    for r in rows:
        r["checkpoint"], r["n_action_steps"] = a.checkpoint, a.n_action_steps
    write_jsonl(rows, a.out)
    w = sum(r["outcome"] == "win" for r in rows) / len(rows)
    print(f"{a.split}[{a.start}:{a.start + a.n}]: win rate {w:.3f} | nan {p.nan_count} no_marker {p.no_marker_count} -> {a.out}")


if __name__ == "__main__":
    main()
