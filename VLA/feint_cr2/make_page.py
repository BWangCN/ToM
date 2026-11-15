"""Build the results page (HTML + mp4 files) from eval jsonl, metrics json and showcase recordings.

python -m feint_cr2.make_page --showcase VLA/outputs/showcase --out VLA/outputs/results_page
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = {
    "honest": {"test_id": "VLA/outputs/reference/honest_test_id.jsonl", "test_ood": "VLA/outputs/reference/honest_test_ood.jsonl"},
    "pi05": {"test_id": "VLA/outputs/pi05_credited/eval_test_id_012000.jsonl", "test_ood": "VLA/outputs/pi05_credited/eval_test_ood_012000.jsonl"},
    "cr2": {"test_id": "VLA/outputs/cr2_stage2_credited/eval_test_id_final.jsonl", "test_ood": "VLA/outputs/cr2_stage2_credited/eval_test_ood.jsonl"},
    "cr2_long": {"test_id": "VLA/outputs/cr2_stage2_credited_long/eval_test_id.jsonl", "test_ood": "VLA/outputs/cr2_stage2_credited_long/eval_test_ood.jsonl"},
}
NAMES = {"honest": "Honest sprint", "pi05": "π0.5 (credited, 12k)", "cr2": "Cosmos-Reason2 + expert (stage 2: 3 epochs)",
         "cr2_long": "Cosmos-Reason2 + expert (stage 2: 12 epochs)"}
METRICS = "VLA/outputs/cr2_stage1_credited/metrics_val.json"
GAPS_EVAL = {"honest": "VLA/outputs/gaps/honest_test_id.jsonl", "pi05": "VLA/outputs/gaps/pi05_test_id.jsonl",
             "cr2": "VLA/outputs/gaps/cr2_test_id.jsonl"}
GAPS_SHOWCASE = "VLA/outputs/gaps/showcase"


def load(p):
    return [json.loads(l) for l in open(ROOT / p)]


def wr(rows):
    return sum(r["outcome"] == "win" for r in rows) / max(1, len(rows))


def by(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r["defender"][key]].append(r)
    return {k: (wr(v), len(v)) for k, v in sorted(g.items())}


def pct(x):
    return f"{100 * x:.1f}%"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--showcase", default="VLA/outputs/showcase")
    ap.add_argument("--out", default="VLA/outputs/results_page")
    ap.add_argument("--offline", action="store_true", help="single self-contained file: videos as data URIs, no web fonts")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    (out / "video").mkdir(parents=True, exist_ok=True)

    ev = {p: {s: load(f) for s, f in d.items()} for p, d in EVAL.items()}
    metrics = json.load(open(ROOT / METRICS))
    shows = sorted((ROOT / a.showcase).glob("*.json"), key=lambda p: p.name)
    recs = [json.load(open(p)) for p in shows]
    gaps_dir = ROOT / GAPS_SHOWCASE
    gaps_recs = [json.load(open(p)) for p in sorted(gaps_dir.glob("*.json"))] if gaps_dir.exists() else []
    for r in gaps_recs:                      # same file names as the open-arena showcase: prefix them
        r["src"] = gaps_dir / r["video"]
        r["video"] = "gaps_" + r["video"]
    for r in recs:
        r["src"] = ROOT / a.showcase / r["video"]
    video_src = {}
    for r in recs + gaps_recs:
        src = r.pop("src")
        if a.offline:
            video_src[r["video"]] = "data:video/mp4;base64," + base64.b64encode(src.read_bytes()).decode()
        else:
            shutil.copy(src, out / "video" / r["video"])
            video_src[r["video"]] = f"video/{r['video']}"
    gaps_ev = {p: load(f) for p, f in GAPS_EVAL.items() if (ROOT / f).exists()}

    # group showcase by (split, index)
    groups = defaultdict(dict)
    for r in recs:
        groups[(r["split"], r["index"])][r["policy"]] = r

    def summary_table():
        head = "<tr><th>Policy</th><th>test_id (560)</th><th>test_ood (240)</th></tr>"
        rows = []
        for p in ("honest", "pi05", "cr2", "cr2_long"):
            tid, ood = wr(ev[p]["test_id"]), wr(ev[p]["test_ood"])
            cls = ' class="hl"' if p.startswith("cr2") else ""
            rows.append(f"<tr{cls}><td>{NAMES[p]}</td><td class='num'>{pct(tid)}</td><td class='num'>{pct(ood)}</td></tr>")
        rows.insert(1, "<tr><td>Rule-based expert (data generator, README)</td><td class='num'>31.1%</td><td class='num'>n/a</td></tr>")
        return f"<table>{head}{''.join(rows)}</table>"

    def breakdown(key, title, split="test_id"):
        vals = sorted({k for p in ev for k in by(ev[p][split], key)})
        head = "<tr><th>Policy</th>" + "".join(f"<th>{title} {v}</th>" for v in vals) + "</tr>"
        rows = []
        for p in ("honest", "pi05", "cr2", "cr2_long"):
            b = by(ev[p][split], key)
            rows.append(f"<tr><td>{NAMES[p]}</td>" + "".join(
                f"<td class='num'><span class='bar' style='--w:{100*b[v][0]:.0f}%'></span>{pct(b[v][0])}<small> n={b[v][1]}</small></td>" if v in b else "<td>-</td>" for v in vals) + "</tr>")
        return f"<div class='scroll'><table>{head}{''.join(rows)}</table></div>"

    def metric_tiles():
        items = [("Decision (mode)", metrics["decision_acc"]), ("Side (left / right)", metrics["side_acc"]),
                 ("Defender side vs expert's ToM", metrics["defender_committed_acc"]),
                 ("Defender side vs true belief", metrics["defender_oracle_acc"]),
                 ("Deceived or not", metrics["deceived_acc"])]
        tiles = "".join(f"<div class='tile'><div class='v'>{pct(v)}</div><div class='k'>{escape(k)}</div></div>" for k, v in items)
        tiles += f"<div class='tile'><div class='v'>{metrics['lag_mae']:.2f}</div><div class='k'>Reaction-lag estimate, mean abs error (steps)</div></div>"
        return f"<div class='tiles'>{tiles}</div>"

    def card(rec, vid_id):
        steps = rec.get("reasoning", [])
        tl = "".join(f"<li data-t='{s['t']}'><span class='t'>t={s['t']}</span><pre>{escape(s['reasoning'])}</pre></li>" for s in steps)
        outcome = rec["outcome"]
        return (f"<figure class='card'><video id='{vid_id}' src='{video_src[rec['video']]}' muted playsinline loop controls preload='metadata'></video>"
                f"<figcaption><span class='pill {('win' if outcome == 'win' else 'loss')}'>{escape(outcome)}</span> "
                f"<b>{NAMES[rec['policy']]}</b> · {rec['length']} steps</figcaption>"
                + (f"<ol class='timeline' data-video='{vid_id}'>{tl}</ol>" if steps else "<p class='note'>No language output: this policy maps pixels straight to velocities.</p>")
                + "</figure>")

    def episode_section(i, key, pols, prefix="v"):
        split, index = key
        any_rec = next(iter(pols.values()))
        d = any_rec["defender"]
        cards = "".join(card(pols[p], f"{prefix}{i}{p}") for p in ("cr2", "pi05", "honest") if p in pols)
        return (f"<section class='episode'><h3>{escape(split)} episode {index} · goal {escape(any_rec['true_goal'])} · "
                f"defender lag τ={d['tau']} · gain g={d['g']} · athleticism ρ={d['rho']}</h3>"
                f"<p class='inst'>“{escape(any_rec['instruction'])}”</p><div class='cards'>{cards}</div></section>")

    episodes = "".join(episode_section(i, k, v) for i, (k, v) in enumerate(sorted(groups.items())))
    n_show = len(groups)

    def gaps_section():
        if not gaps_ev:
            return ""
        head = "<tr><th>Policy</th><th>Open arena (test_id)</th><th>Walls, zero-shot (test_id)</th><th>Change</th></tr>"
        rows = []
        for p in ("honest", "pi05", "cr2"):
            if p not in gaps_ev:
                continue
            o, g = wr(ev[p]["test_id"]), wr(gaps_ev[p])
            cls = ' class="hl"' if p == "cr2" else ""
            rows.append(f"<tr{cls}><td>{NAMES[p]}</td><td class='num'>{pct(o)}</td><td class='num'>{pct(g)}</td>"
                        f"<td class='num'>{100 * (g - o):+.1f} pt</td></tr>")
        table = f"<table>{head}{''.join(rows)}</table>"
        ggroups = defaultdict(dict)
        for r in gaps_recs:
            ggroups[(r["split"], r["index"])][r["policy"]] = r
        eps = "".join(episode_section(i, k, v, prefix="g") for i, (k, v) in enumerate(sorted(ggroups.items())))
        return f"""
<h2>Zero-shot: a wall with three openings</h2>
<p>The <code>gaps</code> layout from the human study, ported to the feint-sim arena: two wall segments across the middle of the arena (24–43 % and 57–76 % of the width), leaving a central opening and open sides. The wall sits just below the defender's start zone, so the attacker has to pick a route before it meets the defender. Neither policy has ever seen a wall; the only cue is the gray bars in the image. Both robots slide along a wall when they hit it (the scripted defender does not plan around it either). Same 560 test_id setups, no re-training.</p>
{table}
<p class="how">The honest sprint drives straight at its goal, hits a segment almost head-on and stays there: 186 of its 560 episodes time out. Both learned policies get through, π0.5 slightly more often, and both lose 4 to 15 points against the open arena. π0.5 loses 160 of its 251 open-arena wins and gains 76 new ones; Cosmos-Reason2 loses 111 and gains 88, so the same setups do not win in both arenas. Neither policy chooses an opening deliberately; it steers around what blocks it. Episodes run longer for both (about 33 to 46 steps for Cosmos-Reason2). The videos below show the same three setups as the open-arena section.</p>
{eps}
"""

    head = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            if a.offline else "")
    fonts = ("" if a.offline else
             '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">')
    html = f"""{head}<title>Feint VLA Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
{fonts}
<style>
{"body { margin: 0; }" if a.offline else ""}
/* layout: a lab notebook. one column of running text, full-width tables, video cards in rows of three */
:root {{ --bg:#f7f8f5; --fg:#1b1f1a; --mute:#5c655b; --line:#d6dbd3; --panel:#ffffff; --accent:#1f6f4a; --blue:#2b5fd9; --orange:#d9731f;
        --win:#1f6f4a; --loss:#a63d2f; --font:'IBM Plex Sans', system-ui, sans-serif; --mono:'IBM Plex Mono', ui-monospace, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#15181a; --fg:#e8ebe6; --mute:#9aa39a; --line:#2d3331; --panel:#1d2124; --accent:#5fc08f; --blue:#7ea2ff; --orange:#f0a35c; --win:#5fc08f; --loss:#ef8a7a; color-scheme: dark }} }}
:root[data-theme="dark"] {{ --bg:#15181a; --fg:#e8ebe6; --mute:#9aa39a; --line:#2d3331; --panel:#1d2124; --accent:#5fc08f; --blue:#7ea2ff; --orange:#f0a35c; --win:#5fc08f; --loss:#ef8a7a; color-scheme: dark }}
body {{ background: var(--bg); color: var(--fg); font-family: var(--font); line-height: 1.5; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 24px 64px; }}
main {{ max-width: 1100px; margin: 0 auto; }}
h1 {{ font-size: clamp(1.6rem, 3vw, 2.4rem); font-weight: 600; letter-spacing: -0.01em; margin: 0 0 4px; text-wrap: balance; }}
h2 {{ font-size: 1.25rem; font-weight: 600; margin: 40px 0 12px; padding-top: 12px; border-top: 1px solid var(--line); }}
h3 {{ font-size: 1rem; font-weight: 600; margin: 24px 0 4px; }}
p {{ max-width: 68ch; }}
.lede {{ color: var(--mute); max-width: 68ch; margin: 0 0 16px; }}
.legend {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: .9rem; color: var(--mute); margin: 8px 0 0; }}
.legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; vertical-align: -1px; margin-right: 6px; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; margin: 8px 0; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; color: var(--mute); font-weight: 500; }}
td.num {{ text-align: right; font-family: var(--mono); white-space: nowrap; }}
td.num small {{ color: var(--mute); font-size: .75rem; margin-left: 4px; }}
tr.hl td {{ font-weight: 600; color: var(--accent); }}
.bar {{ display: inline-block; width: 48px; height: 6px; background: var(--line); border-radius: 3px; margin-right: 8px; vertical-align: middle; position: relative; overflow: hidden; }}
.bar::after {{ content: ""; position: absolute; inset: 0; width: var(--w); background: var(--accent); }}
.scroll {{ overflow-x: auto; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 12px 0; }}
.tile {{ background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px; min-width: 0; }}
.tile .v {{ font-family: var(--mono); font-size: 1.6rem; font-weight: 500; color: var(--accent); }}
.tile .k {{ font-size: .85rem; color: var(--mute); }}
.episode {{ margin-top: 8px; }}
.inst {{ color: var(--mute); font-style: italic; margin: 0 0 10px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }}
.card {{ margin: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 10px; min-width: 0; }}
.card video {{ width: 100%; aspect-ratio: 1; max-width: 100%; background: #fff; border-radius: 4px; display: block; }}
figcaption {{ margin: 8px 0 4px; font-size: .95rem; }}
.pill {{ display: inline-block; font-family: var(--mono); font-size: .75rem; padding: 1px 8px; border-radius: 10px; color: #fff; margin-right: 6px; }}
.pill.win {{ background: var(--win); }} .pill.loss {{ background: var(--loss); }}
.timeline {{ list-style: none; margin: 6px 0 0; padding: 0; max-height: 260px; overflow-y: auto; font-size: .82rem; border-top: 1px solid var(--line); }}
.timeline li {{ padding: 6px 4px; border-bottom: 1px dashed var(--line); display: grid; grid-template-columns: 48px 1fr; gap: 6px; cursor: pointer; }}
.timeline li.active {{ background: color-mix(in srgb, var(--accent) 12%, transparent); }}
.timeline .t {{ font-family: var(--mono); color: var(--mute); }}
.timeline pre {{ margin: 0; white-space: pre-wrap; font-family: var(--mono); font-size: .78rem; line-height: 1.35; min-width: 0; }}
.note {{ color: var(--mute); font-size: .85rem; margin: 6px 0 0; }}
.how {{ font-size: .9rem; color: var(--mute); }}
.how code {{ font-family: var(--mono); font-size: .85em; }}
a {{ color: var(--blue); }}
a:focus-visible, li:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ scroll-behavior: auto !important; }} }}
</style>
<main>
<h1>Feint VLA Results</h1>
<p class="lede">Two vision-language-action policies drive the blue robot past a scripted orange defender in the feint-sim arena. Numbers are closed-loop win rates on the held-out defender types (test_id) and on defender parameters outside the training range (test_ood); the videos below replay the same setups for each policy.</p>
<div class="legend"><span><i style="background:var(--blue)"></i>attacker (the policy)</span><span><i style="background:var(--orange)"></i>defender (scripted, reaction lag τ)</span><span><i style="background:#2fa84f"></i>two identical goals; only the instruction says which one counts</span></div>

<h2>Win rate</h2>
{summary_table()}
<p class="how">Re-query every 2 steps (0.2 s). The honest sprint runs straight at the true goal and is the floor; the rule-based expert generated the training data and is the natural ceiling for imitation. Both learned policies trained on the 1,035 <em>credited</em> episodes (wins the expert's feint produced).</p>

<p class="how">Training the action expert four times longer (12 epochs instead of 3) lowers its validation flow loss from 0.285 to 0.258 and adds about 3 points on test_id; test_ood moves by 2.5 points, which is inside the noise of 240 episodes. The loss is flat after about 5 epochs, so a longer stage 2 is not where the remaining gap to π0.5 comes from.</p>

<h3>By defender reaction lag (test_id)</h3>
{breakdown("tau", "τ")}
<h3>By defender athleticism (test_id)</h3>
{breakdown("rho", "ρ")}
<h3>Out-of-distribution defenders (test_ood)</h3>
{breakdown("tau", "τ", "test_ood")}

<h2>What the reasoning model says</h2>
<p>The Cosmos-Reason2 backbone writes three lines before every action chunk: <code>Decision</code> (its maneuver), <code>Defender</code> (what it believes about the defender: which side it has committed to, whether it was deceived, its reaction lag), and <code>Because</code>. Greedy generation on 1,000 validation steps, scored against the expert's own theory-of-mind record and against the defender's true belief.</p>
{metric_tiles()}

<h2>Episodes</h2>
<p>{n_show} setups replayed with each policy. Click a reasoning line to jump the video to that step; the active line follows playback. The reasoning model samples its text (temperature 0.6), so a replay can end differently from the evaluation run. The Cosmos-Reason2 videos are from the 3-epoch stage 2 checkpoint.</p>
{episodes}

{gaps_section()}
<h2>How it was trained</h2>
<p class="how">Stage 1: full fine-tune of Cosmos-Reason2-2B on reasoning text + 16 discrete action tokens (4,725 steps, 66 min on one H200). Stage 2: VLM frozen, a 0.42B flow-matching action expert reads the VLM's KV cache (stop-gradient) and denoises the (8, 2) velocity chunk (3 epochs: 2,364 steps at batch 64, 23 min; 12-epoch rerun: 18,900 steps at batch 32, 134 min). Recipe after Alpamayo-R1 (NVIDIA, arXiv 2511.00088); model code from the Alpamayo 1.5 release; data from feint-sim 1.6.0. π0.5 baseline: LeRobot port, full fine-tune, best checkpoint at 12k steps.</p>
</main>
<script>
(function () {{
  const FPS = 10;
  document.querySelectorAll('.timeline').forEach(function (ol) {{
    const video = document.getElementById(ol.dataset.video);
    const items = Array.from(ol.querySelectorAll('li'));
    items.forEach(function (li) {{
      li.tabIndex = 0;
      const go = function () {{ video.currentTime = Number(li.dataset.t) / FPS; video.play().catch(function () {{}}); }};
      li.addEventListener('click', go);
      li.addEventListener('keydown', function (e) {{ if (e.key === 'Enter' || e.key === ' ') {{ e.preventDefault(); go(); }} }});
    }});
    video.addEventListener('timeupdate', function () {{
      const t = video.currentTime * FPS;
      let active = null;
      items.forEach(function (li) {{ if (Number(li.dataset.t) <= t + 0.5) active = li; }});
      items.forEach(function (li) {{ li.classList.toggle('active', li === active); }});
      if (active && ol.scrollHeight > ol.clientHeight) {{
        const top = active.offsetTop - ol.offsetTop;
        if (top < ol.scrollTop || top > ol.scrollTop + ol.clientHeight - 40) ol.scrollTop = top - 20;
      }}
    }});
  }});
}})();
</script>
{"</body></html>" if a.offline else ""}
"""
    name = "feint_vla_results_offline.html" if a.offline else "index.html"
    (out / name).write_text(html)
    print("wrote", out / name, "videos", len(recs), "episodes", n_show)


if __name__ == "__main__":
    main()
