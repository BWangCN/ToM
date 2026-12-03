"""Win rate with a 95 % Wilson interval, game length and malformed rate (brief section 6, metrics)."""
from __future__ import annotations

import math
from collections import Counter


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(games, roles=("attacker", "defender")):
    n = len(games)
    k = sum(g["attacker_win"] for g in games)
    lo, hi = wilson(k, n)
    out = {"games": n, "attacker_wins": k, "attacker_win_rate": k / n, "wilson95": [lo, hi],
           "outcomes": dict(Counter(g["outcome"] for g in games)),
           "mean_length_decision_steps": sum(g["decision_steps"] for g in games) / n,
           "mean_length_sim_steps": sum(g["length"] for g in games) / n}
    for r in roles:
        steps = [s for g in games for s in g["steps"].get(r, [])]
        if steps:
            bad = sum(s["malformed"] for s in steps)
            out[r] = {"decision_steps": len(steps), "malformed": bad, "malformed_rate": bad / len(steps),
                      "malformed_reasons": dict(Counter(s["reason"] for s in steps if s["malformed"]))}
    return out


def subset(games, key):
    """Summaries of the groups of `games` by key(game)."""
    groups = {}
    for g in games:
        groups.setdefault(key(g), []).append(g)
    return {str(k): summarize(v, roles=()) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
