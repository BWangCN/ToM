"""Per-round check of the feint2 detectors against the human annotations.

Usage: python -m sim2d.feint2.annot_check data/human-game-session/0910-114743 logs/feint2/human
Prints, per round, is_feint / is_juke output next to the attacker and defender
free-text annotations and writes rounds_grid.png (red attacker, blue defender,
orange/green = is_feint runs, magenta square = is_juke event, triangles = turns).
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim2d.feint2 import human_logs as H
from sim2d.feint2.detectors import is_feint, is_juke

OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
rounds = H.load_rounds(Path(sys.argv[1]))
PX = H.PX
gA = np.array([-4.8, (900 - 70) * PX]); gB = np.array([+4.8, (900 - 70) * PX])

rows = []
fig, axes = plt.subplots(4, 5, figsize=(20, 22))
for ax, r in zip(axes.ravel(), rounds):
    t = r['t']; dt = float(np.median(np.diff(t)))
    att = H.to_sim_states(r['att_xy'], t); dfd = H.to_sim_states(r['def_xy'], t)
    f, fi = is_feint(att, gA, gB, min_dwell_steps=int(round(0.6 / dt)))
    j, ji = is_juke(att, dfd, dt)
    d_ad = np.linalg.norm(att[:, :2] - dfd[:, :2], axis=1)
    ev = H.turn_events(r['att_xy'], t)
    fwin = None
    if f:
        first = fi['A_run'] if fi['order'] == 'A_to_B' else fi['B_run']
        second = fi['B_run'] if fi['order'] == 'A_to_B' else fi['A_run']
        fwin = (t[first[0]], t[min(first[1], len(t)-1)], t[second[0]], fi['order'])
    ann = [(s['t0'], s['t1'], s['text']) for s in r['annots'].get('attacker', [])]
    dann = [(s['t0'], s['t1'], s['text']) for s in r['annots'].get('defender', [])]
    rows.append(dict(stem=r['stem'], real=r['real_goal'], winner=r['winner'], dur=r['duration'],
                     feint=f, feint_win=fwin, juke=j, juke_t=(ji or {}).get('t_s'), juke_d=(ji or {}).get('d_ad'),
                     juke_turn=(ji or {}).get('turn_deg'),
                     turns=[(round(float(t[k]),2), round(float(d_ad[k]),1)) for k in ev],
                     att_ann=ann, def_ann=dann))
    # panel
    ax.plot(att[:, 0], att[:, 1], 'r-', lw=1); ax.plot(dfd[:, 0], dfd[:, 1], 'b-', lw=1)
    ax.plot(att[0, 0], att[0, 1], 'ro'); ax.plot(dfd[0, 0], dfd[0, 1], 'bo')
    for k in range(0, len(t), 30):  # 1 s ticks
        ax.annotate(f'{t[k]:.0f}', (att[k, 0], att[k, 1]), fontsize=6, color='darkred')
        ax.annotate(f'{t[k]:.0f}', (dfd[k, 0], dfd[k, 1]), fontsize=6, color='navy')
    for k in ev: ax.plot(att[k, 0], att[k, 1], 'k^', ms=6)
    if j: ax.plot(att[ji['t_idx'], 0], att[ji['t_idx'], 1], 'ms', ms=9, mfc='none', mew=2)
    if f:
        for run, c in ((fi['A_run'], 'orange'), (fi['B_run'], 'green')):
            s, e = run[0], min(run[1], len(att)-1)
            ax.plot(att[s:e, 0], att[s:e, 1], color=c, lw=4, alpha=0.5)
    for (x0, y0, c) in ((-4.8, gA[1], 'g'), (4.8, gB[1], 'g')):
        ax.add_patch(plt.Rectangle((x0-2.133, y0-1.067), 4.266, 2.134, fill=False, ec=c))
    ax.set_xlim(-8, 8); ax.set_ylim(0, 24); ax.set_aspect('equal')
    ax.set_title(f"{r['stem'][-8:]} real={r['real_goal']} {r['winner']} {r['duration']:.1f}s\nfeint={f} juke={j}", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'rounds_grid_annot_check.png', dpi=90)

for x in rows:
    print(f"\n### {x['stem']}  real={x['real']} winner={x['winner']} dur={x['dur']:.1f}s")
    print(f"  detector: feint={x['feint']} {x['feint_win']}  juke={x['juke']} t={x['juke_t']} d={x['juke_d']} turn={x['juke_turn']}")
    print(f"  turn events (t, d_ad): {x['turns']}")
    for a in x['att_ann']: print(f"  ATT [{a[0]:.1f}-{a[1]:.1f}] {a[2]}")
    for a in x['def_ann']: print(f"  DEF [{a[0]:.1f}-{a[1]:.1f}] {a[2]}")
