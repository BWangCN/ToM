"""Win-rate tables from evaluate.py jsonl files.

python -m feint_pi05.report VLA/outputs/*/eval_test_id.jsonl --out VLA/outputs/report_test_id.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

REFERENCE = {"honest sprint (test_id, README)": 0.089, "expert (test_id, README)": 0.311}


def _wr(rows):
    return {"n": len(rows), "win_rate": sum(r["outcome"] == "win" for r in rows) / max(1, len(rows))}


def summarize(rows):
    by_tau, by_rho, outcomes = defaultdict(list), defaultdict(list), defaultdict(int)
    for r in rows:
        by_tau[r["defender"]["tau"]].append(r)
        by_rho[r["defender"]["rho"]].append(r)
        outcomes[r["outcome"]] += 1
    return {**_wr(rows), "by_tau": {k: _wr(v) for k, v in sorted(by_tau.items())},
            "by_rho": {k: _wr(v) for k, v in sorted(by_rho.items())}, "outcomes": dict(outcomes)}


def markdown(summaries):
    lines = ["| policy | n | win rate | outcomes |", "|---|---|---|---|"]
    for name, v in REFERENCE.items():
        lines.append(f"| {name} | 560 | {v:.3f} | reference |")
    for label, s in summaries.items():
        lines.append(f"| {label} | {s['n']} | {s['win_rate']:.3f} | {s['outcomes']} |")
    for key, title in (("by_tau", "tau"), ("by_rho", "rho")):
        vals = sorted({k for s in summaries.values() for k in s[key]})
        if not vals:
            continue
        lines += ["", f"Win rate by {title}:", "", "| policy | " + " | ".join(map(str, vals)) + " |",
                  "|---|" + "---|" * len(vals)]
        for label, s in summaries.items():
            cells = [f"{s[key][v]['win_rate']:.2f} ({s[key][v]['n']})" if v in s[key] else "-" for v in vals]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    summaries = {}
    for f in a.files:
        rows = [json.loads(l) for l in open(f)]
        summaries[rows[0].get("label") or f] = summarize(rows)
    md = markdown(summaries)
    print(md)
    if a.out:
        open(a.out, "w").write(md)


if __name__ == "__main__":
    main()
