"""Closed-loop evaluation of a policy in feint_sim.vla_env.FeintEnv.

python -m feint_pi05.evaluate --checkpoint VLA/outputs/<job>/checkpoints/last/pretrained_model \
       --split test_id --n 560 --n-action-steps 2 --out VLA/outputs/<job>/eval_test_id.jsonl
python -m feint_pi05.evaluate --policy honest --split test_id --n 560 --out VLA/outputs/reference/honest_test_id.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from feint_sim.vla_env import FeintEnv, honest_policy


def _row(i, obs, label):
    info = obs["info"]
    return {"index": i, "outcome": info["outcome"], "length": obs["t"], "defender": info["defender"],
            "true_goal": info["true_goal"], "label": label}


def run(policy_fn, split, n, start=0, label="", reset_fn=None, log_every=20):
    env = FeintEnv(split=split)
    rows, t0 = [], time.time()
    for i in range(start, start + n):
        obs = env.reset(i)
        if reset_fn:
            reset_fn()
        while not obs["done"]:
            obs = env.step(policy_fn(obs))
        rows.append(_row(i, obs, label))
        if (i - start + 1) % log_every == 0:
            w = sum(r["outcome"] == "win" for r in rows) / len(rows)
            print(f"[{label}] {i - start + 1}/{n} win {w:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return rows


def run_honest(split, n, start=0):
    env = FeintEnv(split=split)
    act = honest_policy(env)
    rows = []
    for i in range(start, start + n):
        obs = env.reset(i)
        while not obs["done"]:
            obs = env.step(act(obs))
        rows.append(_row(i, obs, "honest"))
    return rows


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--policy", default=None, help="'honest' for the reference baseline")
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--n", type=int, default=560)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.policy == "honest":
        rows = run_honest(a.split, a.n, a.start)
    else:
        from .policy import load_policy
        fp = load_policy(a.checkpoint, device=a.device, n_action_steps=a.n_action_steps)
        parts = Path(a.checkpoint).resolve().parts
        job = parts[parts.index("checkpoints") - 1] if "checkpoints" in parts else Path(a.checkpoint).name
        label = a.label or f"{job}:k{a.n_action_steps}"
        rows = run(fp.act, a.split, a.n, a.start, label=label, reset_fn=fp.reset)
        for r in rows:
            r["checkpoint"], r["n_action_steps"] = a.checkpoint, a.n_action_steps
        print(f"nan actions replaced: {fp.nan_count}")
    write_jsonl(rows, a.out)
    w = sum(r["outcome"] == "win" for r in rows) / len(rows)
    print(f"{a.split}: {len(rows)} episodes, win rate {w:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
