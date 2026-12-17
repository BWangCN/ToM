"""Tables and the figure for the report on a self-play run, from pool_test.jsonl (selfplay.audit.pool_test) and the
run's metrics.jsonl. No GPU.

python -m selfplay.audit.pool_report --test <pool_test.jsonl> --metrics <run>/metrics.jsonl --out <assets dir>

Writes tables.md and dev_curves.png into --out. Versions are compared on the same scenarios with an exact McNemar test
(two-sided binomial test on the scenarios that only one of the two won).
"""
import argparse
import json
from math import comb
from pathlib import Path

from .. import stats


def mcnemar(a, b):
    """a, b: lists of bool on the same scenarios. -> (only a, only b, two-sided exact p)."""
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n, k = n10 + n01, min(n10, n01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, p


def ci(k, n):
    lo, hi = stats.wilson(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.test)]
    cell = {(r["attacker"], r["defender"]): r for r in rows}
    is_v = lambda s: s[0] == "v" and s[1:].isdigit()
    av = sorted({r["attacker"] for r in rows if is_v(r["attacker"])})
    dv = sorted({r["defender"] for r in rows if is_v(r["defender"])})
    fams = [r["defender"] for r in rows if r["attacker"] == av[0] and not is_v(r["defender"])]
    kinds = [r["attacker"] for r in rows if r["defender"] == dv[0] and not is_v(r["attacker"])]
    L = []

    L += ["## Cross-play matrix: the attacker's win rate", "", "| Attacker | " + " | ".join(f"defender {d}" for d in dv) + " |",
          "| --- |" + " --- |" * len(dv)]
    for x in av:
        L.append(f"| {x} | " + " | ".join(ci(cell[x, d]["attacker_wins"], cell[x, d]["games"]) for d in dv) + " |")

    def compare(title, pairs):
        L.extend(["", f"## {title}", "", "| Comparison | Opponent | Win rate, earlier | Win rate, later | Difference | Only earlier won | Only later won | p |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"])
        for label, opp, old, new in pairs:
            n10, n01, p = mcnemar(new, old)
            L.append(f"| {label} | {opp} | {sum(old) / len(old):.3f} | {sum(new) / len(new):.3f} | {100 * (sum(new) - sum(old)) / len(old):+.1f} | {n01} | {n10} | {p:.4f} |")

    w = lambda x, d: cell[x, d]["attacker_win_by_scenario"]
    lose = lambda x, d: [not v for v in w(x, d)]
    pa = [(f"attacker {o} → {n}", f"defender {d}" if is_v(d) else f"`{d}`", w(o, d), w(n, d))
          for o, n in zip(av, av[1:]) for d in dv + fams] + \
         [(f"attacker {av[0]} → {av[-1]}", f"defender {d}" if is_v(d) else f"`{d}`", w(av[0], d), w(av[-1], d)) for d in dv + fams if len(av) > 2]
    compare("Attacker versions, scenario by scenario (the attacker's wins)", pa)
    pd = [(f"defender {o} → {n}", f"attacker {x}" if is_v(x) else f"`{x}`", lose(x, o), lose(x, n))
          for o, n in zip(dv, dv[1:]) for x in av + kinds] + \
         [(f"defender {dv[0]} → {dv[-1]}", f"attacker {x}" if is_v(x) else f"`{x}`", lose(x, dv[0]), lose(x, dv[-1])) for x in av + kinds if len(dv) > 2]
    compare("Defender versions, scenario by scenario (the defender's wins)", pd)

    L += ["", "## Attacker versions against the scripted defenders: the attacker's win rate", "",
          "| Attacker | " + " | ".join(f"`{f}`" for f in fams) + " | all four | train (tau, g) | held-out (tau, g) |", "| --- |" + " --- |" * (len(fams) + 3)]
    for x in av:
        tot, sub = [0, 0], {True: [0, 0], False: [0, 0]}
        for f in fams:
            r = cell[x, f]
            tot[0] += r["attacker_wins"]; tot[1] += r["games"]
            for won, held in zip(r["attacker_win_by_scenario"], r["held_out_defender"]):
                sub[held][0] += won; sub[held][1] += 1
        L.append(f"| {x} | " + " | ".join(ci(cell[x, f]["attacker_wins"], cell[x, f]["games"]) for f in fams)
                 + f" | {ci(*tot)} | {ci(*sub[False])} ({sub[False][1]}) | {ci(*sub[True])} ({sub[True][1]}) |")

    L += ["", "## Defender versions against the scripted attackers: the defender's win rate", "",
          "| Defender | " + " | ".join(f"`{k}`" for k in kinds) + " |", "| --- |" + " --- |" * len(kinds)]
    for d in dv:
        L.append(f"| {d} | " + " | ".join(ci(cell[k, d]["games"] - cell[k, d]["attacker_wins"], cell[k, d]["games"]) for k in kinds) + " |")

    L += ["", "## Attacker: belief accuracy against the scripted defenders (all four families pooled), agreement and malformed", "",
          "| Attacker | committed | deceived | lag | def_mode | Agreement vs scripted | Agreement vs defender versions | Malformed (max over cells) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for x in av:
        acc = {}
        for f in fams:
            m = cell[x, f]["models"]["attacker"]
            for k, v in m["belief_accuracy"].items():
                c = acc.setdefault(k, [0.0, 0]); n = m["belief_labelled"][k]; c[0] += (v or 0) * n; c[1] += n
        ag_s = sum(cell[x, f]["models"]["attacker"]["agreement_rate"] for f in fams) / len(fams)
        ag_n = sum(cell[x, d]["models"]["attacker"]["agreement_rate"] for d in dv) / len(dv)
        mal = max(cell[x, o]["models"]["attacker"]["malformed_rate"] for o in dv + fams)
        L.append(f"| {x} | " + " | ".join(f"{acc[k][0] / acc[k][1]:.3f}" for k in ("committed", "deceived", "lag", "def_mode"))
                 + f" | {ag_s:.3f} | {ag_n:.3f} | {100 * mal:.2f} % |")

    L += ["", "## Defender: `lean` accuracy by opponent, agreement and malformed", "",
          "| Defender | " + " | ".join(f"vs attacker {x}" if is_v(x) else f"vs `{x}`" for x in av + kinds) + " | Agreement (mean) | Malformed (max over cells) |",
          "| --- |" + " --- |" * (len(av) + len(kinds) + 2)]
    for d in dv:
        ms = [cell[x, d]["models"]["defender"] for x in av + kinds]
        L.append(f"| {d} | " + " | ".join(f"{m['belief_accuracy']['lean']:.3f}" for m in ms)
                 + f" | {sum(m['agreement_rate'] for m in ms) / len(ms):.3f} | {100 * max(m['malformed_rate'] for m in ms):.2f} % |")

    L += ["", "## Outcomes and game length in the matrix", "", "| Attacker | Defender | Outcomes | Mean length (decision steps) |", "| --- | --- | --- | --- |"]
    for x in av:
        for d in dv:
            r = cell[x, d]
            L.append(f"| {x} | {d} | " + ", ".join(f"{k} {v}" for k, v in r["outcomes"].items()) + f" | {r['mean_length']:.1f} |")
    (out / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    evs = [json.loads(l) for l in open(a.metrics)]
    evs = [r for r in evs if "eval" in r]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = {"v0": "#1f6fb4", "latest": "#c8553d", "scripted": "#6b6b6b"}
    for ax, role in zip(axes, ("attacker", "defender")):
        other = "defender" if role == "attacker" else "attacker"
        series = {}
        for r in evs:
            if r["role"] != role:
                continue
            key = "v0" if r["opponent"] == "v0" else (r["opponent"] if r["opponent"].startswith("v") else "scripted")
            pts = series.setdefault((key, r["opponent"]), {})
            pts[r["iteration"]] = r                       # the turn-end and the next turn-start evaluation are the same model
        for (key, name), pts in series.items():
            xs = sorted(pts)
            ys = [pts[i]["win_rate"] for i in xs]
            lo = [pts[i]["win_rate"] - pts[i]["wilson95"][0] for i in xs]
            hi = [pts[i]["wilson95"][1] - pts[i]["win_rate"] for i in xs]
            color = colors["v0"] if key == "v0" else colors["scripted"] if key == "scripted" else colors["latest"]
            label = f"{other} v0 (SFT)" if key == "v0" else f"scripted {name}" if key == "scripted" else f"{other} {name}"
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, lw=1.6, capsize=2.5, color=color,
                        ls="-" if key in ("v0", "scripted") else ("--" if name == "v1" else ":"), label=label)
        ax.axvline(20, color="#bbbbbb", lw=0.8)
        ax.set_title(f"{role.capitalize()}: win rate on the dev set (200 games, 95 % interval)", fontsize=10)
        ax.set_xlabel(f"{role} iterations (a turn is 20)")
        ax.set_xticks(range(0, 41, 5)); ax.set_ylim(0.2, 0.9); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    axes[0].set_ylabel("win rate of the learner")
    fig.tight_layout()
    fig.savefig(out / "dev_curves.png", dpi=150)


if __name__ == "__main__":
    main()
