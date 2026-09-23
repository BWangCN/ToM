import json

from sim2d.feint2 import sanity
from sim2d.feint2.config import make_sim_env as make_env


def test_evaluate_has_extended_keys():
    env = make_env(seed=0)
    name, mk_att, mk_def, note = sanity.LADDER[3]      # row 4: both enabled
    r = sanity.evaluate(env, lambda: mk_att(env), lambda: mk_def(env), n_episodes=5, base_seed=0)
    for k in ('attacker_win_rate', 'feint_rate', 'juke_rate', 'mean_feint_strength',
              'mean_min_d_ad', 'win_given_feint', 'win_given_juke', 'outcomes'):
        assert k in r
    assert r['n_episodes'] == 5


def test_cli_writes_json(tmp_path):
    out = tmp_path / 'res.json'
    sanity.main(['--rows', '1', '--episodes', '3', '--out', str(out)])
    data = json.loads(out.read_text())
    assert 'row1_straight_vs_defender' in data
    assert data['row1_straight_vs_defender']['n_episodes'] == 3


def test_sweep_brake(tmp_path):
    out = tmp_path / 'res.json'
    sanity.main(['--rows', 'none', '--sweep', 'brake', '--episodes', '2', '--out', str(out)])
    data = json.loads(out.read_text())
    assert len(data['sweep_brake']) == 4
    assert {row['brake_speed'] for row in data['sweep_brake']} == {1.0, 1.5, 2.0, 3.0}
