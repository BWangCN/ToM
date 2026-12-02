"""Phase 0, task 3 support: how the belief fields of the SFT annotations relate to the simulator's truth, measured
on the SFT training data (metadata only, CPU). A preview of the phase-2 agreement table for the draft label rules
in configs/selfplay/schema_map.yaml.

python -m selfplay.audit.sft_beliefs
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .common import setup

SIDE = {"L": "left", "R": "right"}


def share(c):
    n = sum(c.values())
    return {k: round(v / n, 4) for k, v in c.most_common()} | {"n": n}


def main(argv=None):
    args, cfg, paths, run, say = setup("phase0-sft-beliefs", argv=argv)
    import torch
    from feint_cr2.paths import DATASET_ROOT
    th = yaml.safe_load(open(paths["schema_map"]))["thresholds"]
    out = {}

    # Defender: `lean` (its guess of the attacker's goal) against the true goal.
    metas = {}
    lean, by_phase, by_kind, guard, tag, side_eq = Counter(), defaultdict(Counter), defaultdict(Counter), Counter(), Counter(), Counter()
    for p in sorted(Path(paths["sft_data_defender"]).glob("shard_*.pt")):
        for e in torch.load(p):
            m = e["meta"]
            ep = m["episode_id"]
            if ep not in metas:
                metas[ep] = json.load(open(Path(paths["l2_episodes"]) / m["split"] / ep / "meta.json"))
            em = metas[ep]
            b, true = m["belief"], SIDE[em["true_goal"]]
            v = "undecided" if abs(b) < th["lean_threshold"] else ("right" if b > 0 else "left")
            r = "undecided" if v == "undecided" else ("true goal" if v == true else "decoy")
            lean[r] += 1
            by_phase[min(2, int(3 * m["t"] / max(1, em["length"])))][r] += 1
            by_kind["honest-control episodes" if em["honest_control"] else "feint episodes"][r] += 1
            guard[SIDE.get(m["l2"]["att_reads_side"], "none")] += 1
            tag[m["l2"]["tag"] or "none"] += 1
            if m["mode"] == "GUARD":
                side_eq[m["coc"].split("\n")[0].split()[2] == v] += 1
    out["defender"] = {"episodes": len(metas), "lean_vs_true_goal": share(lean),
                       "by_game_third": {("first", "middle", "last")[k]: share(v) for k, v in sorted(by_phase.items())},
                       "by_episode_kind": {k: share(v) for k, v in by_kind.items()},
                       "thinks_i_guard_values": share(guard), "decision_tag_values": share(tag),
                       "decision_side_equals_lean": share(side_eq)}
    say("defender", json.dumps(out["defender"]))

    # Attacker: its written estimates of the defender against the scripted defender's own variables.
    metas, com, dec, mode, lag = {}, Counter(), Counter(), Counter(), Counter()
    for p in sorted(Path(paths["sft_data_attacker"]).glob("shard_*.pt")):
        for e in torch.load(p):
            m = e["meta"]
            ep = (m["split"], m["episode_id"])
            if ep not in metas:
                metas[ep] = json.load(open(Path(DATASET_ROOT) / "episodes" / ep[0] / ep[1] / "meta.json"))
            em, t, o = metas[ep], m["tom"], m["oracle"]
            b = o["def_belief"]
            truth = "none" if abs(b) < th["commit_threshold"] else ("R" if b > 0 else "L")
            com[t["def_committed_side"] == truth] += 1
            decoy = "R" if em["true_goal"] == "L" else "L"
            dec[bool(t["def_deceived"]) == (truth == decoy)] += 1
            mode[t["def_mode_hat"] == o["def_mode"]] += 1
            lag[int(t["tau_hat"]) == int(em["defender"]["tau"])] += 1
    out["attacker"] = {"episodes": len(metas),
                       "agreement_of_sft_annotation_with_scripted_truth": {
                           "committed": share(com), "deceived": share(dec), "def_mode": share(mode), "lag": share(lag)}}
    say("attacker", json.dumps(out["attacker"]))
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
