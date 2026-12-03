"""Diagnosis, part 3: how the SFT defender behaves in the recorded phase-1 games on each action path (CPU only).
Per path and attacker kind: outcome, length, how often the Decision and the leaning side change from one decision
step to the next, how much the executed command changes, speed, and how close the defender gets.

python -m selfplay.diagnose.games --out reports/assets/<name>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import config as C
from .states import KINDS

RUNS = {"expert": "p1-expert-eval_test", "token T 0": "p1-token-T0-eval_test", "token T 0.5": "p1-token-T0.5-eval_test",
        "token T 0.7": "p1-token-T0.7-eval_test"}


def game_stats(g):
    st = g["steps"]["defender"]
    cmd = np.asarray(g["cmd"]["defender"])[::2]                 # the first command of each decision step
    a, d = np.asarray(g["traj"]["attacker"]), np.asarray(g["traj"]["defender"])
    dist = np.linalg.norm(a[:, :2] - d[:, :2], axis=1)
    modes = [(s["fields"] or {}).get("mode") for s in st]
    leans = [(s["fields"] or {}).get("lean") for s in st]
    pairs = [(x, y) for x, y in zip(modes[:-1], modes[1:]) if x and y]
    lp = [(x, y) for x, y in zip(leans[:-1], leans[1:]) if x and y]
    ang = np.degrees(np.abs((np.diff(np.arctan2(cmd[:, 1], cmd[:, 0])) + np.pi) % (2 * np.pi) - np.pi)) if len(cmd) > 1 else np.zeros(0)
    eng = [i for i, m in enumerate(modes) if m == "ENGAGE"]
    return {"win": g["attacker_win"], "steps": g["decision_steps"],
            "mode_switch": np.mean([x != y for x, y in pairs]) if pairs else np.nan,
            "lean_switch": np.mean([x != y for x, y in lp]) if lp else np.nan,
            "lean_lr_flip": np.mean([{x, y} == {"left", "right"} for x, y in lp]) if lp else np.nan,
            "turn": ang.mean() if len(ang) else np.nan, "big_turn": (ang > 90).mean() if len(ang) else np.nan,
            "engage_share": np.mean([m == "ENGAGE" for m in modes if m]),
            "first_engage_dist": dist[2 * eng[0]] if eng else np.nan, "never_engage": not eng,
            "speed": np.abs(d[1:, 3]).mean(), "cmd_speed": np.linalg.norm(cmd, axis=1).mean(),
            "min_dist": dist.min(), "path": np.linalg.norm(np.diff(d[:, :2], axis=0), axis=1).sum()}


COLS = (("win", "attacker win", 3), ("steps", "decision steps", 1), ("mode_switch", "Decision changes per step", 3),
        ("lean_switch", "leaning value changes per step", 3), ("lean_lr_flip", "left↔right flips per step", 3),
        ("turn", "mean turn of the command between steps (deg)", 1), ("big_turn", "share of turns over 90°", 3),
        ("engage_share", "share of steps in ENGAGE", 3), ("never_engage", "games with no ENGAGE", 3),
        ("first_engage_dist", "distance to the attacker at first ENGAGE", 3), ("cmd_speed", "commanded speed", 3),
        ("speed", "actual speed (arena units/s)", 3), ("min_dist", "closest approach", 3))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    runs = C.resolve(C.load()["paths"]["output_root"]) / "runs"
    out, res = [], {}
    for scope in ("all kinds",) + KINDS:
        rows = []
        for name, rd in RUNS.items():
            gs = []
            for kind in (KINDS if scope == "all kinds" else (scope,)):
                gs += [game_stats(json.loads(l)) for l in open(runs / rd / "games" / f"{kind}__sft_def.jsonl")]
            for sub, sel in (("all games", gs), ("attacker won", [g for g in gs if g["win"]]), ("attacker lost", [g for g in gs if not g["win"]])):
                if scope != "all kinds" and sub != "all games":
                    continue
                m = {k: float(np.nanmean([g[k] for g in sel])) for k, _, _ in COLS}
                res[f"{scope}|{name}|{sub}"] = m | {"n": len(sel)}
                rows.append([name, sub, len(sel)] + [f"{m[k]:.{n}f}" for k, _, n in COLS])
        out += [f"#### SFT defender in the phase-1 games, attacker: {scope}",
                "| path | games | n | " + " | ".join(c for _, c, _ in COLS) + " |", "|---|---|---|" + "---|" * len(COLS)]
        out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]
    p = Path(a.out); p.mkdir(parents=True, exist_ok=True)
    (p / "games_tables.md").write_text("\n".join(out))
    json.dump(res, open(p / "games.json", "w"), indent=1)
    print("\n".join(out[: 2 + 3 + 12]))


if __name__ == "__main__":
    main()
