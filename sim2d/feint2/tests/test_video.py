import numpy as np

from sim2d.feint2 import video
from sim2d.feint2.config import make_sim_env as make_env


def test_plot_and_pick(tmp_path):
    env = make_env(seed=0)
    ep = video.pick_episode(env, cfg_kwargs={}, defender_name='intercept',
                            pick='first', n_search=1, base_seed=5)
    assert ep['seed'] == 5
    png = video.plot_episode(ep, tmp_path / 'ep.png')
    assert png.exists() and png.stat().st_size > 1000


def test_phase_colors_cover_all_phases():
    from sim2d.feint2.attacker import TwoLayerFeintAttacker
    for p in TwoLayerFeintAttacker.PHASES:
        assert p in video.PHASE_COLORS


def test_animate_short(tmp_path):
    env = make_env(seed=0, max_episode_seconds=2.0)
    ep = video.pick_episode(env, cfg_kwargs={}, defender_name='intercept',
                            pick='first', n_search=1, base_seed=0)
    mp4 = video.animate_episode(ep, tmp_path / 'ep.mp4', fps=10)
    assert mp4.exists() and mp4.stat().st_size > 1000
