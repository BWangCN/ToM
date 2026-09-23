"""Analyse tom-human-study round logs (env.json + traj.json [+ annot.*.json]).

    python -m sim2d.feint2.human_logs data/human-game-session/0910-114743 \
        --out logs/feint2/human

Produces:
  rounds.csv / summary.json      per-round table + aggregate numbers
  trajectories.png               small multiples of every round (px, y up)
  reaction.png                   defender reaction-delay + attacker turn-distance histograms
  printed report                 the same numbers, plus the players' own annotations

Coordinates: the study logs pixels with y DOWN (0 = top). Sim conversion
uses 900 px = 24 m and flips y, matching sim2d/feint2/config.py::HUMAN_STUDY_CFG.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.feint2.defender import intercept_point  # noqa: E402
from sim2d.feint2.detectors import is_feint, is_juke  # noqa: E402

PX = 24.0 / 900.0          # metres per pixel


# ---------------------------------------------------------------- loading
def load_rounds(log_dir: Path) -> List[Dict]:
    rounds = []
    for env_path in sorted(log_dir.glob('*.env.json')):
        env = json.loads(env_path.read_text())
        traj_path = log_dir / env['trajectoryFile']
        if not traj_path.exists():
            continue
        traj = json.loads(traj_path.read_text())
        cols = traj['columns']
        arr = np.array([[np.nan if v is None else float(v) for v in s] for s in traj['samples']])
        col = {c: arr[:, i] for i, c in enumerate(cols)}
        stem = env_path.name.replace('.env.json', '')
        annots = {}
        for who in ('attacker', 'defender'):
            p = log_dir / f'{stem}.annot.{who}.json'
            if p.exists():
                annots[who] = json.loads(p.read_text()).get('segments', [])
        rounds.append({
            'stem': stem, 'session': env.get('session', stem.split('_')[0]),
            'round': env['round'], 'real_goal': env['realGoal'],
            'winner': env['outcome']['winner'], 'end_reason': env['outcome']['endReason'],
            'duration': float(env['outcome']['duration']), 'controls': env.get('controls'),
            'params': env['params'], 'goals': env['goals'],
            't': col['t'],
            'def_xy': np.stack([col['def_x'], col['def_y']], 1),
            'def_in': np.stack([col['def_ix'], col['def_iy']], 1),
            'att_xy': np.stack([col['att_x'], col['att_y']], 1),
            'att_in': np.stack([col['att_ix'], col['att_iy']], 1),
            'annots': annots,
        })
    return rounds


# ---------------------------------------------------------------- helpers
def _angle(v: np.ndarray) -> np.ndarray:
    """per-sample angle of a 2-vector series; nan where the vector is ~0."""
    a = np.arctan2(v[:, 1], v[:, 0])
    a[np.hypot(v[:, 0], v[:, 1]) < 1e-6] = np.nan
    return a


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _smooth_vel(xy: np.ndarray, t: np.ndarray, win: int = 5) -> np.ndarray:
    v = np.gradient(xy, t, axis=0)
    k = np.ones(win) / win
    return np.stack([np.convolve(v[:, 0], k, 'same'), np.convolve(v[:, 1], k, 'same')], 1)


def turn_events(xy: np.ndarray, t: np.ndarray, turn_deg: float = 60.0,
                window_s: float = 0.33, min_speed: float = 50.0, merge_s: float = 0.5) -> List[int]:
    """Indices where the MOTION direction (smoothed velocity) changes by
    >= turn_deg within window_s while moving faster than min_speed (px/s).
    Mouse control gives continuous headings, so commanded-input jumps are
    too rare to use; motion turns are what the opponent can actually see."""
    v = _smooth_vel(xy, t)
    a = np.arctan2(v[:, 1], v[:, 0])
    sp = np.hypot(v[:, 0], v[:, 1])
    dt = float(np.median(np.diff(t)))
    w = max(1, int(round(window_s / dt)))
    events, last_t = [], -1e9
    k = w
    while k < len(a):
        if sp[k] > min_speed and sp[k - w] > min_speed \
                and np.degrees(abs(_wrap(a[k] - a[k - w]))) >= turn_deg and t[k] - last_t >= merge_s:
            events.append(k - w // 2)          # centre of the turn
            last_t = t[k]
            k += w
            continue
        k += 1
    return events


def defender_response_delay(rnd: Dict, k_event: int, resp_deg: float = 30.0,
                            max_s: float = 1.5) -> Optional[float]:
    """Seconds until the defender's commanded direction moves >= resp_deg
    from what it was at the attacker's turn (or from stop to moving)."""
    t, d_in = rnd['t'], rnd['def_in']
    a = _angle(d_in)
    a0 = a[k_event]
    for k in range(k_event + 1, len(t)):
        if t[k] - t[k_event] > max_s:
            return None
        if np.isnan(a0):
            if not np.isnan(a[k]):
                return float(t[k] - t[k_event])
            continue
        if not np.isnan(a[k]) and np.degrees(abs(_wrap(a[k] - a0))) >= resp_deg:
            return float(t[k] - t[k_event])
    return None


def xcorr_delay(rnd: Dict, max_s: float = 1.5) -> Optional[float]:
    """Lag maximising the correlation between |d angle/dt| of the attacker's
    and the defender's commanded directions (whole-round estimate)."""
    t = rnd['t']
    dt = float(np.median(np.diff(t)))
    def rate(v):
        a = _angle(v)
        r = np.abs(_wrap(np.diff(a)))
        r[np.isnan(r)] = 0.0
        return r
    ra, rd = rate(rnd['att_in']), rate(rnd['def_in'])
    if ra.std() < 1e-9 or rd.std() < 1e-9:
        return None
    ra = (ra - ra.mean()) / ra.std()
    rd = (rd - rd.mean()) / rd.std()
    best, best_lag = -1e9, None
    for lag in range(0, int(max_s / dt) + 1):
        if lag >= len(ra) - 5:
            break
        c = float(np.mean(ra[:len(ra) - lag] * rd[lag:]))
        if c > best:
            best, best_lag = c, lag
    return None if best_lag is None else best_lag * dt


def defender_strategy(rnd: Dict) -> Dict[str, float]:
    """Mean cosine between the defender's commanded direction and three
    candidate targets, plus the share of samples each candidate wins."""
    p = rnd['params']
    t, d_xy, d_in, a_xy = rnd['t'], rnd['def_xy'], rnd['def_in'], rnd['att_xy']
    v_a = _smooth_vel(a_xy, t)
    goal_line_y = max(g['y'] + g['h'] for g in rnd['goals'])          # bottom edge of goals (px, y down)
    cos = {'pursuit': [], 'intercept': [], 'shadow_x': [], 'retreat': [], 'guard_line': []}
    wins = {k: 0 for k in cos}
    n = 0
    for k in range(len(t)):
        if np.hypot(*d_in[k]) < 1e-6 or np.hypot(*(a_xy[k] - d_xy[k])) < p['catchDist']:
            continue
        u_in = d_in[k] / np.hypot(*d_in[k])
        cands = {}
        v = a_xy[k] - d_xy[k]
        cands['pursuit'] = v / np.hypot(*v)
        cands['retreat'] = -cands['pursuit']
        sol = intercept_point(a_xy[k], v_a[k], d_xy[k], float(p['defenderSpeed']))
        if sol is not None and np.hypot(*(sol[0] - d_xy[k])) > 1e-6:
            v = sol[0] - d_xy[k]
            cands['intercept'] = v / np.hypot(*v)
        v = np.array([a_xy[k][0], d_xy[k][1]]) - d_xy[k]
        if np.hypot(*v) > 1e-6:
            cands['shadow_x'] = v / np.hypot(*v)
        v = np.array([a_xy[k][0], goal_line_y + 60.0]) - d_xy[k]     # stand just below the goal line at the attacker's x
        if np.hypot(*v) > 1e-6:
            cands['guard_line'] = v / np.hypot(*v)
        if len(cands) < 5:
            continue
        n += 1
        scores = {c: float(np.dot(u_in, u)) for c, u in cands.items()}
        for c, s in scores.items():
            cos[c].append(s)
        wins[max(scores, key=scores.get)] += 1
    out = {f'cos_{c}': (float(np.mean(v)) if v else float('nan')) for c, v in cos.items()}
    out.update({f'share_{c}': (wins[c] / n if n else float('nan')) for c in wins})
    # how long the defender holds a commanded direction (>=45 deg changes split segments)
    a = _angle(d_in)
    holds, start = [], None
    for k in range(1, len(t)):
        if np.isnan(a[k]):
            start = None
            continue
        if start is None or np.isnan(a[k - 1]):
            start = t[k]
            continue
        if np.degrees(abs(_wrap(a[k] - a[k - 1]))) >= 45.0:
            holds.append(t[k] - start)
            start = t[k]
    out['hold_median_s'] = float(np.median(holds)) if holds else float('nan')
    out['n_samples'] = n
    # where the defender stands: distance below the goal line (m) and gap to the attacker (m)
    out['def_from_goal_line_med_m'] = float(np.median(d_xy[:, 1] - goal_line_y) * PX)
    out['def_ahead_of_att_med_m'] = float(np.median(a_xy[:, 1] - d_xy[:, 1]) * PX)
    return out


def to_sim_states(xy_px: np.ndarray, t: np.ndarray) -> np.ndarray:
    """px (y down) -> sim2d state rows [x, y, theta, v, omega] in metres."""
    x = (xy_px[:, 0] - 300.0) * PX
    y = (900.0 - xy_px[:, 1]) * PX
    xy = np.stack([x, y], 1)
    v = _smooth_vel(xy, t)
    theta = np.arctan2(v[:, 1], v[:, 0])
    speed = np.hypot(v[:, 0], v[:, 1])
    # hold the last heading while stationary so the detectors do not see noise
    for k in range(1, len(theta)):
        if speed[k] < 0.3:
            theta[k] = theta[k - 1]
    return np.stack([x, y, theta, speed, np.zeros_like(x)], 1)


def attacker_analysis(rnd: Dict) -> Dict:
    t = rnd['t']
    dt = float(np.median(np.diff(t)))
    att = to_sim_states(rnd['att_xy'], t)
    dfd = to_sim_states(rnd['def_xy'], t)
    gA = np.array([-4.8, (900 - 70) * PX])
    gB = np.array([+4.8, (900 - 70) * PX])
    feint, finfo = is_feint(att, gA, gB, min_dwell_steps=int(round(0.6 / dt)))
    juke, jinfo = is_juke(att, dfd, dt)
    d_ad = np.linalg.norm(att[:, :2] - dfd[:, :2], axis=1)
    events = turn_events(rnd['att_xy'], t)
    v = _smooth_vel(rnd['att_xy'], t)
    vx = v[:, 0]
    # lateral wiggles: sign changes of vx with |vx| > 60 px/s on both sides
    sgn = np.sign(np.where(np.abs(vx) > 60.0, vx, 0.0))
    nz = sgn[sgn != 0]
    wiggles = int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0
    return {
        'wiggles': wiggles,
        'is_feint': bool(feint), 'is_juke': bool(juke),
        'juke_d_ad': (jinfo or {}).get('d_ad'), 'juke_t': (jinfo or {}).get('t_s'),
        'turn_times': [float(t[k]) for k in events],
        'turn_d_ad': [float(d_ad[k]) for k in events],
        'min_d_ad': float(np.nanmin(d_ad)),
        'delays': [defender_response_delay(rnd, k) for k in events],
        'xcorr_delay': xcorr_delay(rnd),
    }


# ---------------------------------------------------------------- figures
def plot_trajectories(rounds: List[Dict], out_png: Path):
    n = len(rounds)
    cols = 5
    rows_ = math.ceil(n / cols)
    fig, axes = plt.subplots(rows_, cols, figsize=(3.0 * cols, 4.2 * rows_))
    axes = np.atleast_1d(axes).ravel()
    for ax, r in zip(axes, rounds):
        for g in r['goals']:
            real = g['id'] == r['real_goal']
            ax.add_patch(Rectangle((g['x'], g['y']), g['w'], g['h'],
                                   color='#34d17a' if real else '#888888', alpha=0.35 if real else 0.2))
        ax.plot(r['att_xy'][:, 0], r['att_xy'][:, 1], color='#4aa8ff', lw=1.6, label='attacker')
        ax.plot(r['def_xy'][:, 0], r['def_xy'][:, 1], color='#ff5a5a', lw=1.6, ls='--', label='defender')
        ax.plot(*r['att_xy'][-1], 'o', color='#4aa8ff', ms=4)
        ax.plot(*r['def_xy'][-1], 'o', color='#ff5a5a', ms=4)
        ax.set_xlim(0, 600)
        ax.set_ylim(900, 0)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{r['session'][-6:]} r{r['round']:02d} real={r['real_goal']} {r['winner']}/{r['end_reason']} {r['duration']:.1f}s",
                     fontsize=7)
    for ax in axes[n:]:
        ax.axis('off')
    axes[0].legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def plot_reaction(delays: List[float], xcorr: List[float], turn_d: List[float], out_png: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].hist(delays, bins=np.arange(0, 1.55, 0.1), color='#ff5a5a')
    axes[0].set_title('defender response delay per attacker turn (s)')
    axes[1].hist(xcorr, bins=np.arange(0, 1.55, 0.1), color='#c0392b')
    axes[1].set_title('per-round cross-correlation lag (s)')
    axes[2].hist(turn_d, bins=np.arange(0, 13, 1.0), color='#4aa8ff')
    axes[2].set_title('attacker-defender distance at attacker turns (m)')
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('log_dir')
    ap.add_argument('--out', default=str(_ROOT / 'logs' / 'feint2' / 'human'))
    args = ap.parse_args(argv)
    log_dir = Path(args.log_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rounds = load_rounds(log_dir)
    print(f'{len(rounds)} rounds from {log_dir}')

    table = []
    all_delays, all_xcorr, all_turn_d = [], [], []
    for r in rounds:
        a = attacker_analysis(r)
        s = defender_strategy(r)
        d = [x for x in a['delays'] if x is not None]
        all_delays += d
        if a['xcorr_delay'] is not None:
            all_xcorr.append(a['xcorr_delay'])
        all_turn_d += a['turn_d_ad']
        row = {'session': r['session'][-6:], 'round': r['round'], 'real': r['real_goal'], 'winner': r['winner'],
               'reason': r['end_reason'], 'dur_s': round(r['duration'], 2),
               'feint': a['is_feint'], 'juke': a['is_juke'],
               'juke_d_ad': None if a['juke_d_ad'] is None else round(a['juke_d_ad'], 2),
               'n_turns': len(a['turn_times']), 'wiggles': a['wiggles'],
               'turn_d_ad': [round(x, 1) for x in a['turn_d_ad']],
               'delay_med': None if not d else round(float(np.median(d)), 2),
               'xcorr': None if a['xcorr_delay'] is None else round(a['xcorr_delay'], 2),
               'min_d_ad': round(a['min_d_ad'], 2),
               'def_cos_pursuit': round(s['cos_pursuit'], 2), 'def_cos_intercept': round(s['cos_intercept'], 2),
               'def_cos_shadow': round(s['cos_shadow_x'], 2), 'def_cos_retreat': round(s['cos_retreat'], 2),
               'def_cos_guard': round(s['cos_guard_line'], 2), 'def_hold_s': round(s['hold_median_s'], 2),
               'def_from_goal_m': round(s['def_from_goal_line_med_m'], 1),
               'def_ahead_m': round(s['def_ahead_of_att_med_m'], 1),
               'def_share': {k[6:]: round(v, 2) for k, v in s.items() if k.startswith('share_')},
               'att_note': ' | '.join(seg.get('text') or str(seg.get('label')) for seg in r['annots'].get('attacker', [])),
               'def_note': ' | '.join(seg.get('text') or str(seg.get('label')) for seg in r['annots'].get('defender', [])),
               }
        table.append(row)

    # ---- print
    hdr = ['session', 'round', 'real', 'winner', 'reason', 'dur_s', 'feint', 'juke', 'juke_d_ad', 'n_turns',
           'wiggles', 'turn_d_ad', 'delay_med', 'xcorr', 'min_d_ad', 'def_cos_pursuit', 'def_cos_intercept',
           'def_cos_shadow', 'def_cos_retreat', 'def_cos_guard', 'def_hold_s', 'def_from_goal_m', 'def_ahead_m']
    print('\n' + ' | '.join(hdr))
    for row in table:
        print(' | '.join(str(row[h]) for h in hdr))
    print('\n--- annotations (player\'s own words)')
    for row in table:
        if row['att_note'] or row['def_note']:
            print(f"r{row['round']:02d} [{row['winner']}/{row['reason']}]  ATT: {row['att_note']}  ||  DEF: {row['def_note']}")

    n = len(table)
    att_wins = sum(r['winner'] == 'attacker' for r in table)
    feints = sum(r['feint'] for r in table)
    jukes = sum(r['juke'] for r in table)
    summary = {
        'n_rounds': n,
        'attacker_win_rate': att_wins / n,
        'end_reasons': {k: sum(r['reason'] == k for r in table) for k in {r['reason'] for r in table}},
        'mean_duration_s': float(np.mean([r['dur_s'] for r in table])),
        'feint_rate': feints / n, 'juke_rate': jukes / n,
        'win_given_feint': (sum(r['winner'] == 'attacker' and r['feint'] for r in table) / feints) if feints else None,
        'win_given_juke': (sum(r['winner'] == 'attacker' and r['juke'] for r in table) / jukes) if jukes else None,
        'win_given_neither': (lambda xs: (sum(r['winner'] == 'attacker' for r in xs) / len(xs)) if xs else None)(
            [r for r in table if not r['feint'] and not r['juke']]),
        'defender_delay_event_median_s': float(np.median(all_delays)) if all_delays else None,
        'defender_delay_event_iqr_s': [float(np.percentile(all_delays, 25)), float(np.percentile(all_delays, 75))] if all_delays else None,
        'defender_delay_event_n': len(all_delays),
        'defender_delay_xcorr_median_s': float(np.median(all_xcorr)) if all_xcorr else None,
        'attacker_turn_d_ad_median_m': float(np.median(all_turn_d)) if all_turn_d else None,
        'attacker_turn_d_ad_iqr_m': [float(np.percentile(all_turn_d, 25)), float(np.percentile(all_turn_d, 75))] if all_turn_d else None,
        'defender_cos_mean': {k: float(np.nanmean([r[f'def_cos_{k}'] for r in table])) for k in ('pursuit', 'intercept', 'shadow', 'retreat', 'guard')},
        'defender_share_mean': {k: float(np.nanmean([r['def_share'][k] for r in table])) for k in table[0]['def_share']},
        'defender_hold_median_s': float(np.nanmedian([r['def_hold_s'] for r in table])),
        'defender_from_goal_line_median_m': float(np.nanmedian([r['def_from_goal_m'] for r in table])),
        'defender_ahead_of_attacker_median_m': float(np.nanmedian([r['def_ahead_m'] for r in table])),
        'attacker_wiggles_mean': float(np.mean([r['wiggles'] for r in table])),
        'attacker_turns_mean': float(np.mean([r['n_turns'] for r in table])),
        'win_rate_by_session': {ses: (lambda xs: sum(r['winner'] == 'attacker' for r in xs) / len(xs))([r for r in table if r['session'] == ses]) for ses in sorted({r['session'] for r in table})},
    }
    print('\n--- summary')
    print(json.dumps(summary, indent=2))

    (out / 'summary.json').write_text(json.dumps({'summary': summary, 'rounds': table}, indent=2))
    with open(out / 'rounds.csv', 'w') as f:
        f.write(','.join(hdr) + '\n')
        for row in table:
            f.write(','.join(str(row[h]).replace(',', ';') for h in hdr) + '\n')
    plot_trajectories(rounds, out / 'trajectories.png')
    plot_reaction(all_delays, all_xcorr, all_turn_d, out / 'reaction.png')
    print(f'\nwrote {out}/summary.json, rounds.csv, trajectories.png, reaction.png')
    return summary


if __name__ == '__main__':
    main()
