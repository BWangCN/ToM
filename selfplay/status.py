"""Status page of a self-play run (selfplay.rounds), written from the run's metrics.jsonl and progress.json. No GPU.

python -m selfplay.status --run /srv/shared/mkim229/ToM/selfplay/runs/sp1 --out reports/selfplay-sp1-status.md

The page is overwritten on every call. It holds the evaluations (eval_dev games of the learner against the other role's
v0, its latest version and the fixed scripted opponent of phase 3) and one line per training iteration.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

BASELINE = "turn start"


def read(run):
    rows = []
    f = Path(run) / "metrics.jsonl"
    if f.exists():
        for line in open(f):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:        # a line that is still being written
                    pass
    return rows


def pct(x, digits=1):
    return "–" if x is None else f"{100 * x:.{digits}f} %"


def num(x, digits=3):
    return "–" if x is None else f"{x:.{digits}f}"


def eval_table(rows):
    """One line per (role, iteration): the win rate against each opponent, with the 95 % Wilson interval."""
    evals = [r for r in rows if "eval" in r]
    if not evals:
        return ["No evaluation yet."]
    first_val = {}
    for r in evals:
        first_val.setdefault(r["role"], r["sft_val_loss"])
    points, order = {}, []
    for r in evals:
        key = (r["round"], r["role"], r["iteration"])
        if key not in points:
            points[key] = {"rows": {}, "any": r}
            order.append(key)
        points[key]["rows"]["scripted" if not r["opponent"].startswith("v") else ("v0" if r["opponent"] == "v0" else "latest")] = r
    out = ["| Round | Learner | Iteration | vs SFT (v0) | vs latest version | vs scripted | Malformed | Belief accuracy | SFT val loss |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key in order:
        p = points[key]

        def cell(name):
            r = p["rows"].get(name)
            if r is None:
                return "–"
            lo, hi = r["wilson95"]
            label = f" ({r['opponent']})" if name != "v0" else ""
            return f"{r['win_rate']:.3f} [{lo:.3f}, {hi:.3f}]{label}"

        r = p["rows"].get("scripted") or p["any"]
        acc = ", ".join(f"{f} {num(v)}" for f, v in r["belief_accuracy"].items())
        mal = max(x["malformed_rate"] for x in p["rows"].values())
        val = r["sft_val_loss"]
        change = 100 * (val / first_val[key[1]] - 1) if first_val[key[1]] else 0.0
        out.append(f"| {key[0]} | {key[1]} | {key[2]} | {cell('v0')} | {cell('latest')} | {cell('scripted')} | {pct(mal, 2)} | "
                   f"{acc} (vs scripted) | {val:.4f} ({change:+.1f} %) |")
    return out


def train_table(rows):
    its = [r for r in rows if "rollout" in r]
    if not its:
        return ["No training iteration yet."]
    out = ["| Round | Learner | Iteration | Neural opponent | Win rate, all games | vs neural | vs scripted | KL to SFT | Largest token move | Gradient norm | Malformed | Minutes |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in its:
        ro, up = r["rollout"], r["update"]
        by = ro.get("win_rate_by_opponent", {})
        neural = by.get("latest") or by.get("older")
        kind = "latest" if "latest" in by else "older"
        scr = by.get("scripted")
        out.append(f"| {r['round']} | {r['role']} | {r['iteration'] + 1} | {ro.get('neural_opponent', '–')} ({kind}) | "
                   f"{ro['win_rate']:.3f} | {num(neural and neural['win_rate'])} | {num(scr and scr['win_rate'])} | "
                   f"{up['l_kl']:.3f} | {up.get('kl_token_max', 0):.1f} | {up['grad_norm']:.0f} | {pct(ro['malformed_rate'], 2)} | "
                   f"{r['seconds_total'] / 60:.1f} |")
    return out


def render(run, note=""):
    run = Path(run)
    rows = read(run)
    pf = run / "progress.json"
    progress = json.load(open(pf)) if pf.exists() else {}
    pool = sorted(p.stem for p in (run / "pool").glob("*.pt")) if (run / "pool").exists() else []
    its = [r for r in rows if "rollout" in r]
    last = its[-1] if its else None
    lines = [f"# Self-play run `{run.name}`: status", "",
             f"Written by `selfplay/status.py` on {time.strftime('%Y-%m-%d %H:%M %Z')}. This page is overwritten while the run goes on; "
             "the reports in this folder hold the conclusions.", ""]
    if note:
        lines += [note, ""]
    lines += ["## Where the run is", "",
              f"- Iterations done: " + (", ".join(f"{k} {v}" for k, v in progress.items()) or "none") + ".",
              f"- Last finished iteration: " + (f"round {last['round']}, {last['role']}, iteration {last['iteration'] + 1}" if last else "none") + ".",
              f"- Versions in the pool: " + (", ".join(pool) or "none") + ".", "",
              "## Evaluations", "",
              "Win rate of the learner on the dev set (`eval_dev_v2`), with the 95 % Wilson interval. "
              "The change of the SFT validation loss is against the role's first evaluation.", ""]
    lines += eval_table(rows)
    lines += ["", "## Training iterations", "",
              "Win rates here are from the training games. Their opponents change from one iteration to the next, "
              "so the lines are not comparable with each other; the evaluations above are. KL and the largest move of one token are in nats.", ""]
    lines += train_table(rows)
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="", help="a paragraph put under the title, for example the settings of the run")
    a = ap.parse_args(argv)
    text = render(a.run, a.note)
    tmp = Path(a.out).with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(a.out)


if __name__ == "__main__":
    main()
