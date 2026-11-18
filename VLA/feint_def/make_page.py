"""Build the defender section (and, with `duel` as first arg, the learned-vs-learned section) of the results page (HTML fragment) from the eval rows and the showcase recordings.

PYTHONPATH=VLA python -m feint_def.make_page --rows VLA/outputs/cr2def --showcase VLA/outputs/cr2def/showcase \
    --indices 263 518 211 --out VLA/outputs/cr2def/defender_section.html [--embed]
"""
from __future__ import annotations

import argparse
import base64
import collections
import html
import json
from pathlib import Path

NAMES = {"cr2def": "Cosmos-Reason2 defender (fine-tuned)", "scripteddef": "Scripted GreedyDefender (the teacher)"}


def load(p):
    return {r["index"]: r for r in map(json.loads, open(p))}


def rate(rows):
    return sum(r["defender_win"] for r in rows) / len(rows)


def cell(v, n):
    return f"<td class='num'><span class='bar' style='--w:{v*100:.0f}%'></span>{v*100:.1f}%<small> n={n}</small></td>"


def breakdown(title, A, B, idx, key, order=None):
    g = collections.defaultdict(list)
    for i in idx:
        g[key(A[i])].append(i)
    ks = order or sorted(g, key=str)
    out = [f"<h3>{title}</h3><div class='scroll'><table><tr><th>Defender</th>" + "".join(f"<th>{html.escape(str(k))}</th>" for k in ks) + "</tr>"]
    for lab, R in (("Scripted GreedyDefender", B), ("Cosmos-Reason2 defender", A)):
        out.append(f"<tr{' class=\"hl\"' if R is A else ''}><td>{lab}</td>" + "".join(cell(rate([R[i] for i in g[k]]), len(g[k])) for k in ks) + "</tr>")
    out.append("</table></div>")
    return "".join(out)


def episode_card(rec, vid_id, src, with_timeline):
    dwin = rec["outcome"] != "win"
    pill = "<span class='pill win'>intercepted</span>" if dwin else "<span class='pill loss'>attacker scored</span>"
    s = [f"<figure class='card'><video id='{vid_id}' src='{src}' muted playsinline loop controls preload='metadata'></video>",
         f"<figcaption>{pill} <b>{NAMES[rec['policy']]}</b> · {rec['length']} steps</figcaption>"]
    if with_timeline and rec["reasoning"]:
        s.append(f"<ol class='timeline' data-video='{vid_id}'>")
        for st in rec["reasoning"]:
            s.append(f"<li data-t='{st['t']}'><span class='t'>t={st['t']}</span><pre>{html.escape(st['reasoning'])}</pre></li>")
        s.append("</ol>")
    else:
        s.append("<p class='note'>No language output: the rule follows its belief filter and the GUARD / ENGAGE switch.</p>")
    s.append("</figure>")
    return "".join(s)


def build(rows_dir, showcase, indices, embed):
    A, B = load(Path(rows_dir) / "cr2def_test_id.jsonl"), load(Path(rows_dir) / "scripted_test_id.jsonl")
    T0 = load(Path(rows_dir) / "scripted_tau0_test_id.jsonl")
    idx = sorted(set(A) & set(B) & set(T0))
    t0_rate = rate([T0[i] for i in idx])
    t0a = sum(A[i]["defender_win"] and not T0[i]["defender_win"] for i in idx)
    t0b = sum(T0[i]["defender_win"] and not A[i]["defender_win"] for i in idx)
    both = sum(A[i]["defender_win"] and B[i]["defender_win"] for i in idx)
    oa = sum(A[i]["defender_win"] and not B[i]["defender_win"] for i in idx)
    ob = sum(B[i]["defender_win"] and not A[i]["defender_win"] for i in idx)
    s = ["<h2>The other side: a fine-tuned defender</h2>",
         "<p>Same recipe, opposite role. The orange robot is now the Cosmos-Reason2 policy; it sees the same top-down frame, "
         "its own state and a prompt that does not say which goal is real. Imitation labels are the scripted GreedyDefender's "
         "clean command (its command noise removed), on all 3,800 training episodes, win or lose. The reasoning lines come from "
         "what the rule itself knows: belief lean, range, observation lag, GUARD or ENGAGE. The attacker is the scripted expert "
         "that generated the data, with its feints; a defender win means the attacker never reaches a goal.</p>",
         f"<table><tr><th>Defender</th><th>Defender win rate, test_id ({len(idx)})</th><th>Mean length</th></tr>"
         f"<tr><td>Scripted GreedyDefender (the teacher; reproduces the dataset episodes exactly)</td><td class='num'>{rate([B[i] for i in idx])*100:.1f}%</td>"
         f"<td class='num'>{sum(B[i]['length'] for i in idx)/len(idx):.1f}</td></tr>"
         f"<tr><td>Scripted GreedyDefender with its observation lag removed (τ = 0: sees the current attacker state, as the VLA does)</td><td class='num'>{t0_rate*100:.1f}%</td>"
         f"<td class='num'>{sum(T0[i]['length'] for i in idx)/len(idx):.1f}</td></tr>"
         f"<tr class='hl'><td>Cosmos-Reason2 defender (stage 2, 3 epochs)</td><td class='num'>{rate([A[i] for i in idx])*100:.1f}%</td>"
         f"<td class='num'>{sum(A[i]['length'] for i in idx)/len(idx):.1f}</td></tr></table>",
         f"<p class='how'>Paired on the same {len(idx)} setups against the logged teacher: both intercept {both}, only the fine-tuned defender {oa}, only the scripted one {ob}, "
         f"neither {len(idx)-both-oa-ob} (McNemar χ² = {(abs(oa-ob)-1)**2/(oa+ob):.1f}). But that comparison is not fair: the rule reads the attacker τ steps late, the VLA sees the current frame. "
         f"Give the teacher the same view (τ = 0) and it reaches {t0_rate*100:.1f}%, the student's number; paired, {t0a} episodes go to the student and {t0b} to the no-lag teacher. "
         "The fine-tuned defender has therefore learned a policy as good as its teacher would be with its eyes open, and no better. It is not the same policy: the no-lag teacher's "
         "result depends on its pursuit law (bearing 91.8%, pure 68.9%) while the student, which cannot see the law, plays one blend (79.6% / 81.1%). It is worse than every teacher "
         "variant when the attacker never feints, where it commits to an intercept the honest runner outruns.</p>"]
    s.append(breakdown("By defender reaction lag τ (test_id)", A, B, idx, lambda r: f"τ {r['defender']['tau']}"))
    s.append(breakdown("By defender athleticism ρ (test_id)", A, B, idx, lambda r: f"ρ {r['defender']['rho']}"))
    s.append(breakdown("By pursuit law and observation lag", A, B, idx, lambda r: f"{r['defender']['law']} · lag {r['lag_bucket']}"))
    s.append(breakdown("Did the attacker feint?", A, B, idx, lambda r: "feint (JAB or CUT)" if any(k in r["attacker_modes"] for k in ("JAB", "CUT")) else "honest run only",
                       ["honest run only", "feint (JAB or CUT)"]))
    s.append("<h3>Episodes</h3><p>Three of the attacker-page setups replayed with each defender against the scripted attacker. "
             "Click a reasoning line to jump the video to that step. Text is sampled (temperature 0.6), so a replay can end differently from the evaluation run.</p>")
    for k, i in enumerate(indices):
        recs = {p: json.load(open(Path(showcase) / f"{p}_test_id_{i:03d}.json")) for p in ("cr2def", "scripteddef")}
        r = recs["cr2def"]; d = r["defender"]
        s.append(f"<section class='episode'><h3>test_id episode {i} · attacker's goal {r['true_goal']} · defender type τ={d['tau']} · g={d['g']} · ρ={d['rho']} · {d['law']}</h3>"
                 f"<p class='inst'>“{html.escape(r['instruction'])}”</p><div class='cards'>")
        for p in ("cr2def", "scripteddef"):
            name = f"{p}_test_id_{i:03d}.mp4"
            if embed:
                src = "data:video/mp4;base64," + base64.b64encode((Path(showcase) / name).read_bytes()).decode()
            else:
                src = f"video/{name}"
            s.append(episode_card(recs[p], f"d{k}{p}", src, p == "cr2def"))
        s.append("</div></section>")
    return "\n".join(s) + "\n\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="VLA/outputs/cr2def")
    ap.add_argument("--showcase", default="VLA/outputs/cr2def/showcase")
    ap.add_argument("--indices", type=int, nargs="+", default=[263, 518, 211])
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", action="store_true", help="inline the videos as data URIs (offline page)")
    a = ap.parse_args(argv)
    Path(a.out).write_text(build(a.rows, a.showcase, a.indices, a.embed))
    print(a.out, Path(a.out).stat().st_size, "bytes")




# ---------------------------------------------------------------------------------------------------------------------
# Learned attacker vs learned defender (feint_def.duel)

ATT_NAMES = {"honest": "Honest sprint", "scripted": "Rule-based expert (data generator)", "cr2": "Cosmos-Reason2 attacker (stage 2, 3 epochs)"}
DEF_NAMES = {"scripted": "Scripted GreedyDefender", "cr2def": "Cosmos-Reason2 defender"}


def _aw(r):
    return r["outcome"] == "win"


def duel_card(rec, vid_id, src):
    pill = "<span class='pill win'>attacker scored</span>" if _aw(rec) else "<span class='pill loss'>intercepted</span>"
    s = [f"<figure class='card'><video id='{vid_id}' src='{src}' muted playsinline loop controls preload='metadata'></video>",
         f"<figcaption>{pill} <b>Cosmos-Reason2 attacker vs Cosmos-Reason2 defender</b> · {rec['length']} steps</figcaption>"]
    for who, key in (("Attacker (blue)", "att_reasoning"), ("Defender (orange)", "def_reasoning")):
        s.append(f"<p class='note'><b>{who}</b></p><ol class='timeline' data-video='{vid_id}'>")
        for st in rec[key]:
            s.append(f"<li data-t='{st['t']}'><span class='t'>t={st['t']}</span><pre>{html.escape(st['reasoning'])}</pre></li>")
        s.append("</ol>")
    s.append("</figure>")
    return "".join(s)


def build_duel(duel_dir, rows_dir, reference_honest, showcase, indices, embed):
    D, O = Path(duel_dir), Path(rows_dir)
    M = {("cr2", "cr2def"): load(D / "cr2_vs_cr2def.jsonl"), ("cr2", "scripted"): load(D / "cr2_vs_scripteddef.jsonl"),
         ("honest", "cr2def"): load(D / "honest_vs_cr2def.jsonl"), ("scripted", "cr2def"): load(O / "cr2def_test_id.jsonl"),
         ("scripted", "scripted"): load(O / "scripted_test_id.jsonl"), ("honest", "scripted"): load(reference_honest)}
    idx = sorted(set.intersection(*[set(v) for v in M.values()]))
    def wr(k):
        return sum(_aw(M[k][i]) for i in idx) / len(idx)
    s = ["<h2>Learned attacker vs learned defender</h2>",
         "<p>Both robots driven by fine-tuned policies in the same arena, same released setups. Each cell is the <b>attacker's</b> win rate; "
         "the defender's is one minus that. The scripted pair is the dataset itself; the Cosmos-Reason2 attacker is the 3-epoch stage 2 "
         "checkpoint from the top of the page, the defender the one from the previous section. Each policy was trained only against "
         "its scripted opponent and had never met the other learned policy.</p>",
         f"<table><tr><th>Attacker ↓ · Defender →</th><th>{DEF_NAMES['scripted']}</th><th>{DEF_NAMES['cr2def']}</th></tr>"]
    for a in ("honest", "scripted", "cr2"):
        hl = " class='hl'" if a == "cr2" else ""
        s.append(f"<tr{hl}><td>{ATT_NAMES[a]}</td><td class='num'>{wr((a,'scripted'))*100:.1f}%</td><td class='num'>{wr((a,'cr2def'))*100:.1f}%</td></tr>")
    s.append("</table>")
    A, B = M[("cr2", "cr2def")], M[("cr2", "scripted")]
    oa = sum(_aw(B[i]) and not _aw(A[i]) for i in idx); ob = sum(_aw(A[i]) and not _aw(B[i]) for i in idx)
    s.append(f"<p class='how'>Swapping the scripted defender for the fine-tuned one costs every attacker about a third of its wins: the honest sprint "
             f"falls from {wr(('honest','scripted'))*100:.1f}% to {wr(('honest','cr2def'))*100:.1f}%, the rule-based expert from {wr(('scripted','scripted'))*100:.1f}% to "
             f"{wr(('scripted','cr2def'))*100:.1f}%, the Cosmos-Reason2 attacker from {wr(('cr2','scripted'))*100:.1f}% to {wr(('cr2','cr2def'))*100:.1f}% "
             f"(paired: {oa} setups it wins only against the scripted defender, {ob} only against the learned one). The learned attacker still beats the learned "
             "defender more often than the expert that taught it does (23.4% vs 19.6%), so the ordering of the attackers survives the change of opponent. "
             f"Episodes are shorter against the learned defender ({sum(A[i]['length'] for i in idx)/len(idx):.1f} vs {sum(B[i]['length'] for i in idx)/len(idx):.1f} steps): it closes earlier.</p>")
    # breakdown by the setup's defender type (for the learned defender only rho matters: it sets the orange robot's speed)
    def brk(title, f, note):
        g = collections.defaultdict(list)
        for i in idx:
            g[f(A[i])].append(i)
        ks = sorted(g, key=str)
        out = [f"<h3>{title}</h3><div class='scroll'><table><tr><th>Cosmos-Reason2 attacker vs</th>" + "".join(f"<th>{html.escape(str(k))}</th>" for k in ks) + "</tr>"]
        for lab, R in ((DEF_NAMES["scripted"], B), (DEF_NAMES["cr2def"], A)):
            out.append(f"<tr><td>{lab}</td>" + "".join(cell(sum(_aw(R[i]) for i in g[k]) / len(g[k]), len(g[k])) for k in ks) + "</tr>")
        out.append(f"</table></div><p class='note'>{note}</p>")
        return "".join(out)
    s.append(brk("By the setup's defender reaction lag τ", lambda r: f"τ {r['defender']['tau']}",
                 "τ only applies to the scripted defender. Against it the attacker's win rate climbs with the lag (24.6% → 44.8%); the learned defender has no lag, and the attacker's rate is flat (22–25%)."))
    s.append(brk("By defender athleticism ρ (speed ratio; applies to both defenders)", lambda r: f"ρ {r['defender']['rho']}",
                 "ρ sets the orange robot's top speed for both defenders. The learned defender's edge grows with speed: at ρ 1.25 it holds the attacker to 10.0% (scripted: 22.7%)."))
    s.append("<h3>Episodes</h3><p>The same setups as above plus one the attacker won, both policies reasoning. Two timelines share each video: the attacker's three lines and the defender's. "
             "Click a line to jump the video to that step.</p>")
    for k, i in enumerate(indices):
        rec = json.load(open(Path(showcase) / f"cr2_vs_cr2def_test_id_{i:03d}.json")); d = rec["defender"]
        name = f"cr2_vs_cr2def_test_id_{i:03d}.mp4"
        src = ("data:video/mp4;base64," + base64.b64encode((Path(showcase) / name).read_bytes()).decode()) if embed else f"video/{name}"
        s.append(f"<section class='episode'><h3>test_id episode {i} · attacker's goal {rec['true_goal']} · ρ={d['rho']}</h3>"
                 f"<p class='inst'>“{html.escape(rec['att_instruction'])}” / “{html.escape(rec['def_instruction'])}”</p><div class='cards'>{duel_card(rec, f'u{k}', src)}</div></section>")
    return "\n".join(s) + "\n\n"


def main_duel(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--duel", default="VLA/outputs/duel")
    ap.add_argument("--rows", default="VLA/outputs/cr2def")
    ap.add_argument("--honest", default="VLA/outputs/reference/honest_test_id.jsonl")
    ap.add_argument("--showcase", default="VLA/outputs/duel/showcase")
    ap.add_argument("--indices", type=int, nargs="+", default=[16, 263, 518, 211])
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", action="store_true")
    a = ap.parse_args(argv)
    Path(a.out).write_text(build_duel(a.duel, a.rows, a.honest, a.showcase, a.indices, a.embed))
    print(a.out, Path(a.out).stat().st_size, "bytes")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "duel":
        main_duel(sys.argv[2:])
    else:
        main()
