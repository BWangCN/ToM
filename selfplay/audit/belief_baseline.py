"""Phase 2: belief accuracy and agreement rate of the SFT models on the phase-1 games (brief section 7), CPU only.

For every matchup file of the given baseline runs and every role played by a model: the share of labelled decision
steps whose written belief equals the hindsight label (per field; a malformed step counts as wrong), how many steps
carry a label, and the agreement rate between the declared Decision and the executed action (well-formed steps).

python -m selfplay.audit.belief_baseline --config configs/selfplay/rerun.yaml --runs r1-token-T0.7-mask-eval_test_v2
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .common import setup


def main(argv=None):
    args, cfg, paths, run, say = setup("phase2-belief-baseline", argv=argv, extra={
        "--runs": dict(nargs="+", required=True), "--set": dict(default=None)})
    from .. import agreement as A, hindsight as H, scenarios
    name = args.set or cfg["eval"].get("test_set", "eval_test")
    lab = H.Labeller(cfg, scenarios.load(name, cfg))
    out = {"set": name, "thresholds": lab.th, "runs": {}}
    for r in args.runs:
        d = Path(r) if Path(r).is_dir() else Path(paths["output_root"]) / "runs" / r
        res = {}
        for f in sorted((d / "games").glob("*.jsonl")):
            games = [json.loads(x) for x in open(f)]
            row = {"games": len(games)}
            for role in games[0]["steps"]:
                hit = {k: [0, 0] for k in H.BELIEF_FIELDS[role]}
                values = {k: Counter() for k in H.BELIEF_FIELDS[role]}
                agr, steps, bad = [0, 0], 0, 0
                for g in games:
                    labels, cs = lab.labels(g, role), A.game_agreement(g, role)
                    for s, l, c in zip(g["steps"][role], labels, cs):
                        steps += 1
                        bad += int(bool(s["malformed"]))
                        if c is not None:
                            agr[0] += c
                            agr[1] += 1
                        for k in hit:
                            if l.get(k) is None:
                                continue
                            hit[k][1] += 1
                            values[k][str(l[k])] += 1
                            hit[k][0] += int(not s["malformed"] and s["fields"] is not None and str(s["fields"].get(k)) == str(l[k]))
                row[role] = {"decision_steps": steps, "malformed": bad,
                             "agreement_rate": round(agr[0] / agr[1], 4) if agr[1] else None,
                             "belief_accuracy": {k: {"accuracy": round(v[0] / v[1], 4) if v[1] else None, "labelled": v[1],
                                                     "labelled_share": round(v[1] / max(1, steps), 4),
                                                     "label_values": dict(values[k].most_common())} for k, v in hit.items()}}
                acc = {k: row[role]["belief_accuracy"][k]["accuracy"] for k in hit}
                say(d.name, f.stem, role, "agreement", row[role]["agreement_rate"], "belief", json.dumps(acc))
            res[f.stem] = row
        out["runs"][d.name] = res
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
