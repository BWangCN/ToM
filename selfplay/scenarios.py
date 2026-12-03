"""Scenario sets (brief section 6, task 4). A scenario is one simulator seed: it fixes the layout, the starts, the
true goal, the scripted defender's parameters and the scripted attacker's style. The sets are stored as files in
selfplay/eval/ and every game checks its seed against the file.

python -m selfplay.scenarios            # writes selfplay/eval/eval_{dev,test}.json and eval_{dev,test}_v2.json

eval_dev / eval_test are version 1 (phase 1 as first run: balanced over the goal side). eval_dev_v2 / eval_test_v2
are balanced over rho as well and are the sets used from the output-order rerun on.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config as C

RELEASED = "test_id_released"       # the 560 released test_id episodes behind the reported SFT numbers (replication only)


def _sim_cfg():
    from feint_sim import load_config, repo_path
    from feint_sim.embodiment import resolve
    return resolve(load_config(repo_path("configs", "default.yaml")))


def _rows(splits_cfg, split, indices, held):
    from feint_sim.generate import episode_setup
    cfg = _sim_cfg()
    rows = []
    for i in indices:
        su = episode_setup(cfg, splits_cfg, split, i, cfg["seed"])
        tau, g = int(su["defender_type"][0]), float(su["defender_type"][1])
        rows.append({"index": int(i), "seed": int(su["seed"]), "true_goal": su["true_goal"],
                     "defender_type": [tau, g, *su["defender_type"][2:]], "lag_bucket": su["lag_bucket"],
                     "honest_control": bool(su["control"]), "held_out_defender": [tau, g] in held})
    return rows


def build(name, cfg):
    """An evaluation set of configs/selfplay/sim_splits.yaml -> dict (not written)."""
    import yaml
    path = C.resolve(cfg["paths"]["sim_splits"])
    sp = yaml.safe_load(open(path))
    held = [[int(a), float(b)] for a, b in yaml.safe_load(open(C.resolve(cfg["paths"]["opponents"])))["defender"]["held_out_combos"]]
    rows = _rows(sp, name, range(sp["splits"][name]["n"]), held)
    for r in rows:
        C.check_seed(r["seed"], "eval", cfg)
    return {"name": name, "splits_file": cfg["paths"]["sim_splits"], "split": name, "scenarios": rows}


def build_balanced(name, cfg, start=1000, span=4000):
    """Version 2 of an evaluation set (brief section 15, 2026-12-03): balanced over the defender body speed rho as
    well as the goal side. Scenarios are taken in seed order from the split's seeds beyond the version-1 set
    (index `start` on) until every (rho, goal side) cell is full; the cells differ by at most one scenario."""
    import yaml
    sp = yaml.safe_load(open(C.resolve(cfg["paths"]["sim_splits"])))
    held = [[int(a), float(b)] for a, b in yaml.safe_load(open(C.resolve(cfg["paths"]["opponents"])))["defender"]["held_out_combos"]]
    base = name.replace("_v2", "")
    n, rhos = cfg["eval"][base], sp["splits"][base]["rho"]
    want = {}
    for k, rho in enumerate(rhos):                     # n / (rho values x 2 sides), the remainder spread evenly
        per = n // len(rhos) + (1 if k < n % len(rhos) else 0)
        left = per // 2 + (per % 2 if k % 2 == 0 else 0)
        want[(float(rho), "L")], want[(float(rho), "R")] = left, per - left
    rows = []
    for r in _rows(sp, base, range(start, start + span), held):
        key = (float(r["defender_type"][2]), r["true_goal"])
        if want.get(key, 0) > 0:
            want[key] -= 1
            rows.append(r)
    assert not any(want.values()), f"not enough candidate scenarios: {want}"
    for r in rows:
        C.check_seed(r["seed"], "eval", cfg)
    return {"name": name, "splits_file": cfg["paths"]["sim_splits"], "split": base, "scenarios": rows}


def training(cfg, indices):
    """Training scenarios (seeds from seeds.train_min): the rows of the given indices of the selfplay_train split."""
    import yaml
    sp = yaml.safe_load(open(C.resolve(cfg["paths"]["sim_splits"])))
    rows = _rows(sp, "selfplay_train", indices, [])
    for r in rows:
        C.check_seed(r["seed"], "train", cfg)
    return {"name": "selfplay_train", "splits_file": cfg["paths"]["sim_splits"], "split": "selfplay_train", "scenarios": rows}


def released_test_id(cfg):
    """The released test_id episodes, by the simulator's own splits file. Their seeds (2,000,000+) are outside the
    evaluation range: this set only replicates the reported numbers and is never used for training or selection."""
    import yaml
    from feint_def.evaluate import dataset_indices
    from feint_sim import load_config, repo_path
    sp = load_config(repo_path("configs", "splits.yaml"))
    held = [[int(a), float(b)] for a, b in sp["held_out_combos"]]
    return {"name": RELEASED, "splits_file": None, "split": "test_id",
            "scenarios": _rows(sp, "test_id", dataset_indices("test_id"), held)}


def load(name, cfg):
    if name == RELEASED:
        return released_test_id(cfg)
    return json.load(open(C.resolve(cfg["paths"]["eval_dir"]) / f"{name}.json"))


def main():
    cfg = C.load()
    out = C.resolve(cfg["paths"]["eval_dir"])
    for name in ("eval_dev", "eval_test"):
        s = build(name, cfg)
        assert len(s["scenarios"]) == cfg["eval"][name]
        json.dump(s, open(out / f"{name}.json", "w"), indent=0)
        rows = s["scenarios"]
        print(name, len(rows), "scenarios, seeds", rows[0]["seed"], "-", rows[-1]["seed"], "| left goal",
              sum(r["true_goal"] == "L" for r in rows), "| held-out defender combo", sum(r["held_out_defender"] for r in rows),
              "| honest-control", sum(r["honest_control"] for r in rows))
    from collections import Counter
    for name in ("eval_dev_v2", "eval_test_v2"):
        s = build_balanced(name, cfg)
        json.dump(s, open(out / f"{name}.json", "w"), indent=0)
        rows = s["scenarios"]
        print(name, len(rows), "scenarios, seeds", rows[0]["seed"], "-", rows[-1]["seed"], "| rho x goal",
              dict(sorted(Counter((r["defender_type"][2], r["true_goal"]) for r in rows).items())),
              "| held-out defender combo", sum(r["held_out_defender"] for r in rows))


if __name__ == "__main__":
    main()
