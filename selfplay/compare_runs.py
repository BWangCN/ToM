"""Phase 1 gate: at temperature 0 the same seed gives the same result twice. Compares two baseline run directories
game by game: outcome, length, every executed command and every generated token.

python -m selfplay.compare_runs <run A> <run B>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def compare(a, b):
    out = {}
    for fa in sorted(Path(a, "games").glob("*.jsonl")):
        fb = Path(b, "games", fa.name)
        if not fb.exists():
            continue
        ga, gb = ([json.loads(l) for l in open(f)] for f in (fa, fb))
        r = {"games": len(ga), "same_outcome": 0, "same_trajectory": 0, "same_tokens": 0, "decision_steps": 0,
             "steps_with_other_tokens": 0}
        for x, y in zip(ga, gb):
            assert x["seed"] == y["seed"]
            r["same_outcome"] += (x["outcome"], x["length"]) == (y["outcome"], y["length"])
            r["same_trajectory"] += x["traj"] == y["traj"]
            ids = [[s.get("ids", s["text"]) for s in g["steps"].get(role, [])] for g in (x, y) for role in ("attacker", "defender")]
            r["same_tokens"] += ids[:2] == ids[2:]
            for role in ("attacker", "defender"):
                sx, sy = x["steps"].get(role, []), y["steps"].get(role, [])
                r["decision_steps"] += max(len(sx), len(sy))
                r["steps_with_other_tokens"] += sum(p.get("ids") != q.get("ids") for p, q in zip(sx, sy)) + abs(len(sx) - len(sy))
        out[fa.stem] = r
    return out


if __name__ == "__main__":
    res = compare(sys.argv[1], sys.argv[2])
    print(json.dumps(res, indent=1))
    n = sum(r["games"] for r in res.values())
    print("identical games:", sum(r["same_trajectory"] for r in res.values()), "of", n)
