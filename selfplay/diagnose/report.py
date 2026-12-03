"""Tables and the figure of the token-against-expert diagnosis.

python -m selfplay.diagnose.report --out reports/assets/<name> --offline-attacker <run> --offline-defender <run> --states <run>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .paths import clip_unit

BLUE, ORANGE = "#1f77b4", "#ff7f0e"
PRED = {"tok_T": "token, SFT text", "exp_T": "expert, SFT text", "tok_G": "token, own greedy text (as run at T 0)",
        "exp_G": "expert, same greedy text", "exp_own": "expert, own sampled text (as run)"}


def dist(pred, target):
    """Euclidean distance per command, in fractions of top speed. pred [N, (k,) 8, 2] -> [N, 8] (mean over k)."""
    if pred.ndim == 4:
        return np.linalg.norm(pred - target[:, None], axis=-1).mean(1)
    return np.linalg.norm(pred - target, axis=-1)


def fmt(x, n=3):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def offline(run, role):
    z = np.load(Path(run) / "chunks.npz")
    rows = json.load(open(Path(run) / "rows.json"))
    t, N = z["target"], len(rows)
    out, res = [], {"n": N}
    d = {k: dist(z[k], t) for k in PRED}
    d["exp_T mean of samples"] = dist(z["exp_T"].mean(1), t)
    res["by_position"] = {k: np.nanmean(v, 0).tolist() for k, v in d.items()}
    out += [f"#### {role}: distance to the SFT target by position in the chunk ({N} validation steps; fraction of top speed)",
            md(["prediction"] + [f"cmd {i + 1}" for i in range(8)] + ["cmd 1–2", "cmd 3–8"],
               [[PRED.get(k, "expert, SFT text, mean of 4 samples")] + [fmt(x) for x in np.nanmean(v, 0)]
                + [fmt(np.nanmean(v[:, :2])), fmt(np.nanmean(v[:, 2:]))] for k, v in d.items()]), ""]
    # the executed commands: clipped to the unit disc
    ex = {k: dist(clip_unit(z[k]), clip_unit(t))[:, :2] for k in PRED}
    med = {k: np.nanmedian(v) for k, v in ex.items()}
    p90 = {k: np.nanpercentile(v[np.isfinite(v)], 90) for k, v in ex.items()}
    res["executed"] = {k: {"mean": float(np.nanmean(v)), "median": float(med[k]), "p90": float(p90[k])} for k, v in ex.items()}
    out += [f"#### {role}: the two executed commands (clipped as the simulator executes them)",
            md(["prediction", "mean", "median", "90th percentile"],
               [[PRED[k], fmt(np.nanmean(v)), fmt(med[k]), fmt(p90[k])] for k, v in ex.items()]), ""]
    # direction and speed of the first command
    def ang(p):
        a = np.arctan2(p[..., 1], p[..., 0]) - np.arctan2(t[:, 0, 1], t[:, 0, 0])[(...,) + (None,) * (p.ndim - 2)]
        return np.degrees(np.abs((a + np.pi) % (2 * np.pi) - np.pi))
    sp_t = np.linalg.norm(t[:, 0], axis=-1)
    rows_ds = []
    for k in PRED:
        p = z[k][..., 0, :]
        sp = np.linalg.norm(p, axis=-1)
        sp = sp.mean(1) if sp.ndim == 2 else sp
        a = ang(p)
        a = a.mean(1) if a.ndim == 2 else a
        rows_ds.append([PRED[k], fmt(np.nanmean(a), 1), fmt(np.nanmedian(a), 1), fmt(np.nanmean(sp)), fmt(np.nanmean(sp - sp_t))])
    out += [f"#### {role}: first command, direction error (degrees) and speed (target mean speed {sp_t.mean():.3f})",
            md(["prediction", "mean angle error", "median angle error", "mean speed", "speed minus target"], rows_ds), ""]
    # the two paths against each other on the same text
    te = {"SFT text": dist(z["exp_T"], z["tok_T"]), "own greedy text": dist(z["exp_G"], z["tok_G"]),
          "two expert samples, SFT text": np.linalg.norm(z["exp_T"][:, 0] - z["exp_T"][:, 1], axis=-1)}
    res["token_vs_expert"] = {k: np.nanmean(v, 0).tolist() for k, v in te.items()}
    out += [f"#### {role}: token chunk against expert chunk, same observation and same text",
            md(["text"] + [f"cmd {i + 1}" for i in range(8)], [[k] + [fmt(x) for x in np.nanmean(v, 0)] for k, v in te.items()]), ""]
    # token accuracy
    ok = (z["tokens_T"] >= 0).all(1)
    acc = (z["tokens_T"][ok] == z["target_tok"][ok]).mean(0)
    be = np.abs(z["tokens_T"][ok] - z["target_tok"][ok]).mean(0)
    res["token_accuracy"], res["token_bin_error"] = acc.tolist(), be.tolist()
    out += [f"#### {role}: action tokens after the SFT text against the target tokens ({int(ok.sum())} steps)",
            md(["", *[f"tok {i + 1}" for i in range(16)]], [["exact match"] + [fmt(x, 2) for x in acc],
                                                          ["mean bin error (of 256)"] + [fmt(x, 1) for x in be]]), ""]
    # shape of the chunks (Beichen's lead)
    def shape(tok):
        tok = tok[(tok >= 0).all(1)].reshape(-1, 8, 2)
        return (tok == tok[:, :1]).all((1, 2)).mean(), np.abs(tok - tok[:, :1]).max((1, 2)).mean()
    gen = np.asarray([[int(round((c + 1) / 2 * 255)) for c in np.ravel(ch)] if np.isfinite(ch).all() else [-1] * 16 for ch in z["tok_G"]])
    sh = {"SFT target": shape(z["target_tok"]), "token path after SFT text": shape(z["tokens_T"]), "token path as run": shape(gen)}
    drift = np.linalg.norm(t - t[:, :1], axis=-1).mean(0)
    res["chunk_shape"] = {k: [float(a), float(b)] for k, (a, b) in sh.items()}
    out += [f"#### {role}: shape of the chunk",
            md(["chunk", "share that is one pair repeated 8 times", "mean largest bin change inside the chunk (of 256)"],
               [[k, fmt(a), fmt(b, 1)] for k, (a, b) in sh.items()]),
            "", "Mean distance of the target's command k from its command 1: " + ", ".join(fmt(x) for x in drift), ""]
    # by the SFT Decision
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["mode"]].append(i)
    out += [f"#### {role}: executed commands (1–2), mean distance to the target, by the SFT Decision",
            md(["Decision", "steps"] + [PRED[k] for k in PRED],
               [[m, len(ix)] + [fmt(np.nanmean(ex[k][ix])) for k in PRED] for m, ix in sorted(by.items())]), ""]
    res["by_decision"] = {m: {k: float(np.nanmean(ex[k][ix])) for k in PRED} | {"n": len(ix)} for m, ix in by.items()}
    res["checks"] = {"greedy_text_equals_sft_text": float(np.mean([r["same_text"] for r in rows])),
                     "greedy_malformed": float(np.mean([r["greedy_malformed"] for r in rows])),
                     "min_p_traj_start_after_cot_end": float(min(r["p_start"] for r in rows)),
                     "greedy_decision_equals_sft": float(np.mean([r["greedy_mode"] == r["mode"] for r in rows]))}
    out += [f"Checks ({role}): " + json.dumps(res["checks"]), ""]
    return "\n".join(out), res


def states(run):
    rows = [r for r in json.load(open(Path(run) / "states.json"))]
    out, res = [], {}
    from .. import config as C
    from .states import KINDS, SOURCES
    runs = C.resolve(C.load()["paths"]["output_root"]) / "runs"
    games = {}
    for src, rd in SOURCES.items():
        for kind in KINDS:
            for l in open(runs / rd / "games" / f"{kind}__sft_def.jsonl"):
                g = json.loads(l)
                games[(src, kind, g["seed"])] = g
    for r in rows:                                     # unit vector from the defender to the attacker at that step
        g = games[(r["source"], r["kind"], r["seed"])]
        v = np.asarray(g["traj"]["attacker"][r["t"]][:2]) - np.asarray(g["traj"]["defender"][r["t"]][:2])
        r["to_att"], r["dist"] = (v / max(np.linalg.norm(v), 1e-9)).tolist(), float(np.linalg.norm(v))

    def stat(rs):
        rs = [r for r in rs if r["token"] is not None]
        tk = clip_unit(np.asarray([r["token"] for r in rs]))
        ex = clip_unit(np.asarray([r["expert"] for r in rs]))
        te = np.asarray([r["teacher"] for r in rs])
        u = np.asarray([r["to_att"] for r in rs])
        return {"n": len(rs), "tok_teacher": float(np.linalg.norm(tk[:, 0] - te, axis=-1).mean()),
                "exp_teacher": float(np.linalg.norm(ex[:, :, 0] - te[:, None], axis=-1).mean()),
                "tok_exp_1": float(np.linalg.norm(ex[:, :, 0] - tk[:, None, 0], axis=-1).mean()),
                "tok_exp_2": float(np.linalg.norm(ex[:, :, 1] - tk[:, None, 1], axis=-1).mean()),
                "exp_exp_1": float(np.linalg.norm(ex[:, 0, 0] - ex[:, 1, 0], axis=-1).mean()),
                "speed_tok": float(np.linalg.norm(tk[:, 0], axis=-1).mean()), "speed_exp": float(np.linalg.norm(ex[:, :, 0], axis=-1).mean()),
                "speed_teacher": float(np.linalg.norm(te, axis=-1).mean()),
                "mode_agree": float(np.mean([r["mode"] == r["teacher_mode"] for r in rs])),
                "appr_tok": float((tk[:, 0] * u).sum(-1).mean()), "appr_exp": float((ex[:, :, 0] * u[:, None]).sum(-1).mean()),
                "appr_teacher": float((te * u).sum(-1).mean())}

    head = ["states from", "group", "steps", "token vs teacher", "expert vs teacher", "token vs expert cmd 1", "cmd 2",
            "expert vs expert cmd 1", "speed token / expert / teacher", "toward the attacker: token / expert / teacher", "Decision = teacher's"]

    def line(src, name, s):
        return [src, name, s["n"], fmt(s["tok_teacher"]), fmt(s["exp_teacher"]), fmt(s["tok_exp_1"]), fmt(s["tok_exp_2"]),
                fmt(s["exp_exp_1"]), f"{s['speed_tok']:.2f} / {s['speed_exp']:.2f} / {s['speed_teacher']:.2f}",
                f"{s['appr_tok']:.2f} / {s['appr_exp']:.2f} / {s['appr_teacher']:.2f}", fmt(s["mode_agree"], 2)]

    for title, key in (("attacker kind", lambda r: r["kind"]), ("the defender's Decision", lambda r: r["mode"]),
                       ("Decision and whether the game was lost", lambda r: f"{r['mode']}, attacker {'won' if r['attacker_win'] else 'lost'}"),
                       ("distance to the attacker", lambda r: "1 far (over 0.45)" if r["dist"] > 0.45 else "2 mid (0.30–0.45)" if r["dist"] > 0.30 else "3 inside the engage radius (under 0.30)"),
                       ("third of the game", lambda r: ("1 first", "2 middle", "3 last")[min(2, int(3 * r["t"] / max(1, r["length"])))])):
        tab = []
        for src in ("token", "expert"):
            groups = defaultdict(list)
            for r in rows:
                if r["source"] == src and r["token"] is not None:
                    groups[key(r)].append(r)
            for name in sorted(groups, key=str):
                s = stat(groups[name])
                res[f"{title}|{src}|{name}"] = s
                tab.append(line(src + " games", name, s))
            s = stat([r for r in rows if r["source"] == src])
            tab.append(line(src + " games", "**all**", s))
            res[f"{title}|{src}|all"] = s
        out += [f"#### Defender on game states, by {title} (first executed command; distances in fractions of top speed)", md(head, tab), ""]
    # Replay check: on the token games' states, the regenerated greedy command against the one the game executed.
    rec = {(k[1], k[2]): g["cmd"]["defender"] for k, g in games.items() if k[0] == "token"}
    tok_rows = [r for r in rows if r["source"] == "token" and r["token"] is not None]
    dv = np.asarray([np.linalg.norm(clip_unit(np.asarray(r["token"][0])) - np.asarray(rec[(r["kind"], r["seed"])][r["t"]])) for r in tok_rows])
    res["checks"] = {"malformed": float(np.mean([r["malformed"] for r in rows])),
                     "token_games_identical_output_to_recorded": float(np.mean([r["same_as_recorded"] for r in tok_rows])),
                     "token_games_regenerated_vs_executed_command": {"mean": float(dv.mean()), "median": float(np.median(dv)),
                                                                      "share_below_0.02": float((dv < 0.02).mean())}}
    out += ["Checks (states): " + json.dumps(res["checks"]), ""]
    return "\n".join(out), res


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(1, 9)
    for ax, role, colour in ((axes[0], "attacker", BLUE), (axes[1], "defender", ORANGE)):
        bp = res[role]["by_position"]
        for k, ls, mk, mfc in (("tok_T", "-", "s", colour), ("exp_T", "-", "o", "white"), ("tok_G", "--", "s", colour), ("exp_own", "--", "o", "white")):
            ax.plot(x, bp[k], ls, marker=mk, color=colour, mfc=mfc, label=PRED[k])
        ax.axvspan(0.6, 2.4, color="0.9", zorder=0)
        ax.text(1.5, 0.95, "executed", ha="center", va="top", fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_title(f"SFT {role}"); ax.set_xlabel("command in the chunk (1 = next simulator step)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[0].set_ylabel("mean distance to the SFT target\n(fraction of top speed)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--offline-attacker"); ap.add_argument("--offline-defender"); ap.add_argument("--states")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    text, res = [], {}
    for role, run in (("attacker", a.offline_attacker), ("defender", a.offline_defender)):
        if run:
            t, res[role] = offline(run, role)
            text.append(t)
    if a.states:
        t, res["states"] = states(a.states)
        text.append(t)
    if "attacker" in res and "defender" in res:
        figure(res, out / "error_by_position.png")
    (out / "diagnosis_tables.md").write_text("\n".join(text))
    json.dump(res, open(out / "diagnosis.json", "w"), indent=1)
    print("\n".join(text))


if __name__ == "__main__":
    main()
