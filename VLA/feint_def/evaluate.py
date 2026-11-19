"""Closed-loop evaluation of a DEFENDER policy against the scripted expert attacker (feint_def.env.DefenderEnv).

python -m feint_def.evaluate --policy scripted --split test_id --n 562 --out VLA/outputs/cr2def/scripted_test_id.jsonl
python -m feint_def.evaluate --policy cr2 --checkpoint VLA/outputs/cr2def_stage2_all/final --n 562 --out ...
--check compares the scripted run's outcomes with the dataset's episode meta (must agree 100%).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from feint_pi05.paths import DATASET_ROOT
from .env import DefenderEnv, scripted_policy


def make_policy(kind, checkpoint, n_action_steps, env, temperature=0.6, l2=None):
    if kind == "scripted":
        return scripted_policy(env), None
    if kind == "l2":
        from .l2_defender import l2_policy
        from .l2_defender import VARIANTS
        l2 = dict(l2 or {})
        knobs = dict(VARIANTS[l2.pop("variant", "passive")])
        lag = l2.pop("lag", None)
        knobs.update({k: v for k, v in l2.items() if v is not None})
        return l2_policy(env, lag=lag, **knobs), None
    if kind == "cr2":
        from feint_cr2.policy import load_policy
        p = load_policy(checkpoint, n_action_steps=n_action_steps, temperature=temperature)
        return p.act, p.reset
    raise ValueError(kind)


def dataset_indices(split, dataset_root=DATASET_ROOT):
    """Env indices of the episodes the release kept for `split` (seed - seed_offset), sorted."""
    import yaml
    off = yaml.safe_load(open(Path(dataset_root) / "config/splits.yaml"))["splits"][split]["seed_offset"]
    return sorted(json.load(open(m))["seed"] - off for m in (Path(dataset_root) / "episodes" / split).glob("ep*/meta.json"))


def run(kind, checkpoint=None, split="test_id", start=0, n=562, n_action_steps=2, label=None, temperature=0.6,
        indices=None, defender_tau=None, defender_sigma_cmd=None, l2=None):
    """defender_tau / defender_sigma_cmd override the scripted GreedyDefender's observation lag and command noise
    (fair-comparison controls: the VLA defender sees the current frame and was trained on clean commands)."""
    env = DefenderEnv(split)
    act, reset = make_policy(kind, checkpoint, n_action_steps, env, temperature, l2=l2)
    rows = []
    for i in (indices if indices is not None else range(start, start + n)):
        obs = env.reset(i)
        if defender_tau is not None:
            dt = env.setup["defender_type"]
            obs = env.reset(i, defender_type=(int(defender_tau),) + tuple(dt[1:]))
        if defender_sigma_cmd is not None:
            env.defender.sigma_cmd = float(defender_sigma_cmd)
        if reset:
            reset()
        modes = Counter()
        while not obs["done"]:
            obs = env.step(act(obs))
            modes[obs["info"]["attacker_mode"]] += 1
        info = obs["info"]
        rows.append({"index": i, "split": split, "policy": label or kind, "outcome": info["outcome"],
                     "defender_type_logged": list(env.setup["defender_type"]),
                     "defender_win": info["outcome"] != "win", "length": obs["t"], "defender": info["defender"],
                     "lag_bucket": info["lag_bucket"], "honest_control": info["honest_control"],
                     "attacker_modes": dict(modes), "true_goal": info["true_goal"]})
    return rows


def summarize(rows):
    n = len(rows)
    wr = sum(r["defender_win"] for r in rows) / n
    return {"n": n, "defender_win_rate": wr, "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "mean_length": sum(r["length"] for r in rows) / n}


def check_against_dataset(rows, split, dataset_root=DATASET_ROOT):
    """Dataset episodes are indexed by seed; seed - seed_offset = env index."""
    import yaml
    sp = yaml.safe_load(open(Path(dataset_root) / "config/splits.yaml"))["splits"][split]
    by_idx = {}
    for m in (Path(dataset_root) / "episodes" / split).glob("ep*/meta.json"):
        j = json.load(open(m))
        by_idx[j["seed"] - sp["seed_offset"]] = j
    agree = tot = 0
    for r in rows:
        j = by_idx.get(r["index"])
        if j is None:
            continue
        tot += 1
        agree += (j["outcome"] == r["outcome"]) and (j["length"] == r["length"])
    return {"compared": tot, "agree": agree, "missing_in_dataset": len(rows) - tot}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("scripted", "cr2", "l2"), required=True)
    ap.add_argument("--l2-variant", default="passive", help="passive | bait | both (feint_def.l2_defender.VARIANTS)")
    ap.add_argument("--l2-hedge", type=float, default=None)
    ap.add_argument("--l2-catch", type=float, default=None)
    ap.add_argument("--l2-read-dist", type=float, default=None)
    ap.add_argument("--l2-lag", type=int, default=None, help="attacker's lag of me assumed by the mirror ToM (default: the episode's true lag)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=562)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--label", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--defender-tau", type=int, default=None, help="scripted defender: override observation lag (0 = sees the current attacker state)")
    ap.add_argument("--defender-sigma-cmd", type=float, default=None, help="scripted defender: override command noise (0 = clean rule)")
    ap.add_argument("--dataset-indices", action="store_true",
                    help="evaluate the released episodes of the split ([start:start+n] of them) instead of indices start..start+n")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    idx = dataset_indices(a.split)[a.start:a.start + a.n] if a.dataset_indices else None
    rows = run(a.policy, a.checkpoint, a.split, a.start, a.n, a.n_action_steps, a.label, a.temperature, indices=idx, defender_tau=a.defender_tau, defender_sigma_cmd=a.defender_sigma_cmd,
               l2={"variant": a.l2_variant, "hedge": a.l2_hedge, "catch": a.l2_catch, "read_dist": a.l2_read_dist, "lag": a.l2_lag})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"split": a.split, "policy": a.label or a.policy, **summarize(rows)}))
    if a.check:
        print(json.dumps({"check": check_against_dataset(rows, a.split)}))


if __name__ == "__main__":
    main()
