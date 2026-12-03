"""Tables and the figure of the phase-1 baseline matrix, from baseline run directories.

python -m selfplay.baseline_report --out reports/assets/<report name> <run directory> [<run directory> ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BLUE, ORANGE = "#1f77b4", "#ff7f0e"


def load(runs):
    """-> {(set, path): {matchup: summary}} (a later run directory overrides an earlier one)."""
    out = {}
    for r in runs:
        for f in sorted(Path(r, "games").glob("*.summary.json")):
            s = json.load(open(f))
            s["run"] = Path(r).name
            out.setdefault((s["set"], s["path"]), {})[s["matchup"]] = s
    return out


def cell(s):
    return "" if s is None else f"{s['attacker_win_rate']:.3f} [{s['wilson95'][0]:.3f}, {s['wilson95'][1]:.3f}]"


def table(data, set_name, paths, matchups, value=cell):
    lines = ["| attacker | defender | " + " | ".join(paths) + " |", "|---|---|" + "---|" * len(paths)]
    for m in matchups:
        a, d = m.split("__")
        if any(m in data.get((set_name, p), {}) for p in paths):
            lines.append(f"| {a} | {d} | " + " | ".join(value(data.get((set_name, p), {}).get(m)) for p in paths) + " |")
    return "\n".join(lines)


def malformed(s):
    if s is None:
        return ""
    return " / ".join(f"{s[r]['malformed_rate'] * 100:.2f}%" if r in s else "–" for r in ("attacker", "defender"))


def figure(data, set_name, paths, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .baseline import DUEL, SFT_A, SFT_D
    marks = ["o", "s", "^", "D", "v", "P", "X"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, role, colour in ((axes[0], "attacker", BLUE), (axes[1], "defender", ORANGE)):
        ms = sorted({m for p in paths for m in data.get((set_name, p), {})
                     if (m.startswith(SFT_A + "__") if role == "attacker" else m.endswith("__" + SFT_D))},
                    key=lambda m: (m != DUEL, m))
        for k, p in enumerate(paths):
            xs, ys, lo, hi = [], [], [], []
            for j, m in enumerate(ms):
                s = data.get((set_name, p), {}).get(m)
                if s is None:
                    continue
                w, (a, b) = s["attacker_win_rate"], s["wilson95"]
                if role == "defender":                       # the defender's win rate = 1 - the attacker's
                    w, a, b = 1 - w, 1 - b, 1 - a
                xs.append(j + (k - (len(paths) - 1) / 2) * 0.13); ys.append(w); lo.append(w - a); hi.append(b - w)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marks[k % len(marks)], color=colour, mfc=colour if k == 0 else "white",
                        alpha=1.0 if k < 2 else 0.75, capsize=2, ms=6, label=p)
        opp = [m.split("__")[1] if role == "attacker" else m.split("__")[0] for m in ms]
        ax.set_xticks(range(len(ms)), opp, rotation=30, ha="right")
        ax.set_xlabel("opponent" + (" (defender)" if role == "attacker" else " (attacker)"))
        ax.set_title(f"SFT {role}: win rate on {set_name}")
        ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8, title="action path")
    axes[0].set_ylabel("win rate of the SFT model (fraction of games), 95 % Wilson interval")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from .baseline import matchups
    data = load(a.runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = []
    for set_name in sorted({k[0] for k in data}):
        paths = sorted({k[1] for k in data if k[0] == set_name and k[1] != "scripted"},
                       key=lambda p: (p != "expert", "mask" in p, p))
        if paths:
            md += [f"### {set_name}: attacker win rate [95 % Wilson]", table(data, set_name, paths, matchups("token")), "",
                   f"### {set_name}: malformed rate, attacker / defender", table(data, set_name, paths, matchups("token"), malformed), "",
                   f"### {set_name}: mean game length (decision steps)",
                   table(data, set_name, paths, matchups("token"), lambda s: "" if s is None else f"{s['mean_length_decision_steps']:.1f}"), ""]
            figure(data, set_name, paths, out / f"baseline_{set_name}.png")
        if (set_name, "scripted") in data:
            md += [f"### {set_name}: scripted against scripted, attacker win rate", table(data, set_name, ["scripted"], matchups("scripted")), ""]
    md.append("Run directories: " + ", ".join(sorted({s["run"] for v in data.values() for s in v.values()})))
    (out / "baseline_tables.md").write_text("\n".join(md) + "\n")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in data.items()}, open(out / "baseline.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
