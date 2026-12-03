"""The draft label rule for the defender's `leaning` field (brief section 15, 2026-12-03), measured on the SFT data:
where the scripted belief computed from the attacker's trajectory is undecided (|b| < lean_threshold) the label is
"undecided", everywhere else it is the true goal. How often the rule gives each value, and how often it equals the
SFT annotation (the side of the same belief). Metadata only, CPU.

python -m selfplay.audit.lean_rule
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
    return {k: round(v / n, 4) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))} | {"n": n}


def main(argv=None):
    args, cfg, paths, run, say = setup("lean-rule", argv=argv)
    import torch
    th = yaml.safe_load(open(paths["schema_map"]))["thresholds"]["lean_threshold"]
    out = {"lean_threshold": th}
    for name, key in (("train", "sft_data_defender"), ("val", "sft_val_defender")):
        metas, label, match, pair = {}, Counter(), Counter(), Counter()
        by_third, by_kind, by_mode, by_g = (defaultdict(Counter) for _ in range(4))
        for p in sorted(Path(paths[key]).glob("shard_*.pt")):
            for e in torch.load(p):
                m = e["meta"]
                ep = m["episode_id"]
                if ep not in metas:
                    metas[ep] = json.load(open(Path(paths["l2_episodes"]) / m["split"] / ep / "meta.json"))
                em, b = metas[ep], m["belief"]
                sft = "undecided" if abs(b) < th else ("right" if b > 0 else "left")       # what the SFT text says
                lab = "undecided" if abs(b) < th else SIDE[em["true_goal"]]                  # the draft rule
                label[lab] += 1
                match[lab == sft] += 1
                pair[f"label {lab} | SFT {sft}"] += 1
                third = ("first", "middle", "last")[min(2, int(3 * m["t"] / max(1, em["length"])))]
                for d, k in ((by_third, third), (by_kind, "honest-control episodes" if em["honest_control"] else "feint episodes"),
                             (by_mode, m["mode"]), (by_g, f"g={em['defender']['g']}")):
                    d[k][lab == sft] += 1
                    d[k]["label " + lab] += 1
        def grp(d):
            return {k: {"match": round(v[True] / (v[True] + v[False]), 4),
                        "undecided": round(v["label undecided"] / (v[True] + v[False]), 4), "n": v[True] + v[False]}
                    for k, v in sorted(d.items())}
        out[name] = {"episodes": len(metas), "label_values": share(label), "matches_sft_annotation": share(match),
                     "label_by_sft": share(pair), "by_game_third": grp(by_third), "by_episode_kind": grp(by_kind),
                     "by_decision": grp(by_mode), "by_teacher_gain": grp(by_g)}
        say(name, json.dumps(out[name]))
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
