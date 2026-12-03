"""The arena on scripted policies (no GPU): it reproduces the existing duel loop, replays exactly, and the lazy
observation equals the simulator's own."""
import numpy as np

from selfplay import arena, config as C, scenarios, stats


def _scen(n=6):
    cfg = C.load()
    s = scenarios.load("eval_dev", cfg)
    return cfg, s, s["scenarios"][:n]


def test_eval_sets_are_balanced_and_in_the_seed_range():
    cfg = C.load()
    for name in ("eval_dev", "eval_test"):
        s = scenarios.load(name, cfg)
        rows = s["scenarios"]
        assert len(rows) == cfg["eval"][name] and s == scenarios.build(name, cfg)
        assert sum(r["true_goal"] == "L" for r in rows) * 2 == len(rows)
        assert all(cfg["seeds"]["eval_min"] <= r["seed"] < cfg["seeds"]["eval_max"] for r in rows)
    a = {r["seed"] for r in scenarios.load("eval_dev", cfg)["scenarios"]}
    assert not a & {r["seed"] for r in scenarios.load("eval_test", cfg)["scenarios"]}


def test_scripted_games_match_the_existing_duel_loop():
    from feint_def.duel import DuelEnv, make_attacker, make_defender, play as duel_play
    cfg, scen, rows = _scen()
    games = arena.play(scen, arena.Scripted("attacker", "default"), arena.Scripted("defender", "l1"), rows=rows)
    env = DuelEnv("eval_dev", splits=str(C.resolve(scen["splits_file"])))
    for g in games:
        ref = duel_play(env, g["index"], make_attacker("scripted", None, env, 2), make_defender("scripted", None, env, 2))
        assert (g["outcome"], g["length"]) == (ref["outcome"], ref["length"])
        assert len(g["traj"]["attacker"]) == g["length"] + 1 and g["decision_steps"] == (g["length"] + 1) // 2
        assert g["scripted"]["defender"][0]["mode"] in ("GUARD", "ENGAGE")


def test_every_scripted_policy_runs_and_replays_exactly():
    cfg, scen, rows = _scen(3)
    for a in arena.ATTACKER_KINDS + ("honest_sprint",):
        for d in arena.DEFENDER_FAMILIES:
            x, y = (arena.play(scen, arena.Scripted("attacker", a), arena.Scripted("defender", d), rows=rows) for _ in range(2))
            assert x == y and all(g["outcome"] in ("win", "loss_capture", "loss_decoy", "timeout") for g in x)


def test_lazy_observation_equals_the_simulators():
    cfg, scen, rows = _scen(1)
    env = arena.make_env(scen)
    env.reset(rows[0]["index"])
    for _ in range(3):
        env.step_both(None, (0.0, -1.0), scripted_attacker=True)
    a, d = env.observe()
    env.skip = False
    ra, rd = env.obs_attacker(), env.obs_defender()
    for x, y in ((a, ra), (d, rd)):
        assert np.array_equal(x["image"], y["image"]) and x["instruction"] == y["instruction"]
        assert x["state"] == y["state"] and x["info"] == y["info"] and x["t"] == y["t"]


class _Fixed:
    """A stand-in for a model policy: a fixed command, every third output malformed."""
    batched, name = True, "fixed"

    def __init__(self, cmd):
        self.cmd, self.calls = cmd, 0

    def query(self, obs_list, batch_size):
        out = []
        for o in obs_list:
            assert o["image"].shape == (256, 256, 3)
            self.calls += 1
            bad = self.calls % 3 == 0
            out.append({"commands": [[0.0, 0.0]] * 2 if bad else [self.cmd] * 2,
                        "record": {"text": "", "malformed": bad, "reason": "frame" if bad else None, "fields": None}})
        return out


def test_batched_policies_and_summary():
    cfg, scen, rows = _scen(4)
    games = arena.play(scen, _Fixed([0.0, 1.0]), _Fixed([0.0, 0.0]), rows=rows)
    for g in games:
        assert len(g["steps"]["attacker"]) == g["decision_steps"] == len(g["steps"]["defender"])
        assert [s["t"] for s in g["steps"]["attacker"]] == list(range(0, g["length"], 2))
        for s, k in zip(g["steps"]["attacker"], range(0, g["length"], 2)):
            assert g["cmd"]["attacker"][k] == ([0.0, 0.0] if s["malformed"] else [0.0, 1.0])
    s = stats.summarize(games)
    assert s["games"] == 4 and 0 <= s["wilson95"][0] <= s["attacker_win_rate"] <= s["wilson95"][1] <= 1
    assert abs(s["attacker"]["malformed_rate"] - 1 / 3) < 0.2


def test_wilson():
    lo, hi = stats.wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert stats.wilson(0, 10)[0] < 1e-9 and stats.wilson(10, 10)[1] > 1 - 1e-9
