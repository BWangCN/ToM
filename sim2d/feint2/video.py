"""Phase-coloured trajectory figure + MP4 for one scripted episode.

    python -m sim2d.feint2.video --pick juke_win --seed 0
    python -m sim2d.feint2.video --pick first --seed 7 --defender L1 --no-mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.animation as animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim2d.rules import L1Defender, L2RuleDefender  # noqa: E402
from sim2d.feint2.config import LOG_DIR, DEFAULT_FEINT_CFG, make_env  # noqa: E402
from sim2d.feint2.attacker import FeintConfig, TwoLayerFeintAttacker  # noqa: E402
from sim2d.feint2.defender import InterceptDefender, HumanLikeDefender  # noqa: E402
from sim2d.feint2.detectors import episode_metrics  # noqa: E402
from sim2d.feint2.rollout import run_episode  # noqa: E402

PHASE_COLORS = {
    'shape': '#f1c40f', 'switch': '#e67e22', 'commit': '#2ecc71', 'straight': '#95a5a6',
    'brake': '#8e44ad', 'jab': '#e74c3c', 'cut': '#c0392b', 'recover': '#16a085',
}
GOAL_RADIUS = 2.0


def _make_defender(name: str, env):
    if name == 'intercept':
        return InterceptDefender(env.defender_params, dt=env.dt)
    if name == 'intercept_d04':
        return InterceptDefender(env.defender_params, dt=env.dt, reaction_delay_s=0.4)
    if name == 'humanlike':
        return HumanLikeDefender(env.defender_params, dt=env.dt, goal_line_y=float(env.goal_A[1]))
    if name == 'L1':
        return L1Defender(env.defender_params, horizon_s=1.5, switch_dwell=6)
    if name == 'L2':
        return L2RuleDefender(env.defender_params)
    raise ValueError(name)


def pick_episode(env, cfg_kwargs: Dict, defender_name: str, pick: str,
                 n_search: int, base_seed: int) -> Dict:
    kw = dict(DEFAULT_FEINT_CFG)
    kw.update(cfg_kwargs)
    attacker = TwoLayerFeintAttacker(env.attacker_params, cfg=FeintConfig(**kw),
                                     dt=env.dt, max_episode_seconds=env.max_episode_seconds,
                                     rng=np.random.default_rng(base_seed))
    defender = _make_defender(defender_name, env)
    first: Optional[Dict] = None
    for i in range(n_search):
        ep = run_episode(env, attacker, defender, seed=base_seed + i)
        ep['metrics'] = episode_metrics(ep)
        ep.update({'arena_x_half': env.arena_x_half, 'arena_y_min': env.arena_y_min,
                   'arena_y_max': env.arena_y_max, 'goal_radius': env.goal_radius,
                   'goal_half_w': getattr(env, 'goal_half_w', None),
                   'goal_half_h': getattr(env, 'goal_half_h', None),
                   'r_body': float(getattr(env, 'r_body', 0.25))})
        first = first or ep
        won = ep['metrics']['winner'] == 'attacker'
        # feint_win / juke_win go by the phase the attacker actually executed
        # ('switch' / 'cut'), not by the observer-side detectors: in the human
        # arena the goal-feint heading is only ~10 deg off straight, which the
        # 25-deg is_feint cone never registers.
        phases = set(ep['phases'])
        lost = ep['metrics']['winner'] == 'defender'
        matched = (pick == 'first' or (pick == 'win' and won) or (pick == 'loss' and lost)
                   or (pick == 'juke_win' and won and 'cut' in phases)
                   or (pick == 'feint_win' and won and 'switch' in phases)
                   or (pick == 'juke_loss' and lost and 'cut' in phases)
                   or (pick == 'feint_loss' and lost and 'switch' in phases))
        if matched:
            ep['pick'] = pick
            return ep
    print(f'[video] no episode matched pick={pick!r} in {n_search} seeds; using first')
    first['pick'] = 'first'      # the file name must say what the episode is, not what was asked
    return first


def _phase_segments(ep: Dict):
    att = ep['attacker']
    phases = ep['phases']
    segs, cols = [], []
    for i, ph in enumerate(phases):
        segs.append([att[i, :2], att[i + 1, :2]])
        cols.append(PHASE_COLORS.get(ph, '#000000'))
    return segs, cols


def _draw_static(ax, ep: Dict):
    xh = float(ep.get('arena_x_half', 12.0))
    ax.set_xlim(-xh - 0.5, xh + 0.5)
    ax.set_ylim(float(ep.get('arena_y_min', -1.0)), float(ep.get('arena_y_max', 24.0)) + 0.8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.25)
    hw, hh = ep.get('goal_half_w'), ep.get('goal_half_h')
    for g, c in ((ep['goal_A'], '#3498db'), (ep['goal_B'], '#e67e22')):
        if hw is not None and hh is not None:
            ax.add_patch(Rectangle((g[0] - hw, g[1] - hh), 2 * hw, 2 * hh, color=c, alpha=0.2))
        else:
            ax.add_patch(Circle(g, float(ep.get('goal_radius', GOAL_RADIUS)), color=c, alpha=0.2))
    ax.plot(*ep['goal_A'], marker='*', markersize=18, color='#2980b9')
    ax.plot(*ep['goal_B'], marker='*', markersize=18, color='#d35400')
    m = ep.get('metrics') or episode_metrics(ep)
    ax.set_title(f"seed={ep['seed']} target={ep['assigned_target']} "
                 f"outcome={m['outcome']} feint={m['is_feint']} juke={m['is_juke']}")


def plot_episode(ep: Dict, out_png: Path) -> Path:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 7.5))
    _draw_static(ax, ep)
    segs, cols = _phase_segments(ep)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=2.5))
    ax.plot(ep['defender'][:, 0], ep['defender'][:, 1], color='#7f8c8d', lw=1.5, ls='--')
    handles = [Line2D([0], [0], color=c, lw=3, label=p) for p, c in PHASE_COLORS.items()]
    handles.append(Line2D([0], [0], color='#7f8c8d', lw=1.5, ls='--', label='defender'))
    ax.legend(handles=handles, loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


def animate_episode(ep: Dict, out_mp4: Path, fps: int = 20, trail: int = 40) -> Path:
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    att, dfd = ep['attacker'], ep['defender']
    n = len(ep['phases'])
    fig, ax = plt.subplots(figsize=(7, 7.5))
    _draw_static(ax, ep)
    lc = LineCollection([], linewidths=2.5)
    ax.add_collection(lc)
    d_line, = ax.plot([], [], color='#7f8c8d', lw=1.5, ls='--')
    # bodies drawn at their physical radius: a catch (centre distance < 2 r_body)
    # then looks like contact, as in the human study's 14 px circles / 26 px catch
    r = float(ep.get('r_body', 0.25))
    a_dot = Circle(att[0, :2], r, color='#2c3e50')
    d_dot = Circle(dfd[0, :2], r, color='#c0392b')
    ax.add_patch(a_dot)
    ax.add_patch(d_dot)
    txt = ax.text(-12, 24, '', fontsize=10, va='top')
    segs, cols = _phase_segments(ep)

    def update(i):
        lo = max(0, i - trail)
        lc.set_segments(segs[lo:min(i, n)])
        lc.set_color(cols[lo:min(i, n)])
        d_line.set_data(dfd[lo:i + 1, 0], dfd[lo:i + 1, 1])
        a_dot.center = att[i, :2]
        d_dot.center = dfd[i, :2]
        txt.set_text(f"t={i * ep['dt']:.2f}s  phase={ep['phases'][min(i, n - 1)]}")
        return lc, d_line, a_dot, d_dot, txt

    # n + 1 frames so the terminal state (the catch / goal entry) is shown
    anim = animation.FuncAnimation(fig, update, frames=n + 1, blit=False)
    anim.save(str(out_mp4), writer=animation.FFMpegWriter(fps=fps))
    plt.close(fig)
    return out_mp4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick', default='juke_win',
                    choices=['first', 'win', 'loss', 'juke_win', 'feint_win', 'juke_loss', 'feint_loss'])
    ap.add_argument('--defender', default='intercept', choices=['intercept', 'intercept_d04', 'humanlike', 'L1', 'L2'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-search', type=int, default=200)
    ap.add_argument('--out-dir', default=str(LOG_DIR / 'viz'))
    ap.add_argument('--no-mp4', action='store_true')
    ap.add_argument('--no-goal-feint', action='store_true')
    ap.add_argument('--no-juke', action='store_true')
    args = ap.parse_args(argv)

    cfg_kwargs = {}
    if args.no_goal_feint:
        cfg_kwargs['goal_feint_enabled'] = False
    if args.no_juke:
        cfg_kwargs['juke_enabled'] = False

    env = make_env(seed=args.seed)
    ep = pick_episode(env, cfg_kwargs, args.defender, args.pick, args.n_search, args.seed)
    stem = f"{ep['pick']}_{args.defender}_seed{ep['seed']}"
    if cfg_kwargs:
        stem += '_' + '_'.join(k.replace('_enabled', '') + '0' for k in cfg_kwargs)
    out_dir = Path(args.out_dir)
    png = plot_episode(ep, out_dir / f'{stem}.png')
    print(f'[video] wrote {png}  metrics={ep["metrics"]}')
    if not args.no_mp4:
        mp4 = animate_episode(ep, out_dir / f'{stem}.mp4')
        print(f'[video] wrote {mp4}')


if __name__ == '__main__':
    main()
