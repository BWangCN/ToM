"""Hindsight labels and the agreement rule on hand-made cases and on scripted games (no GPU)."""
import numpy as np

from selfplay import agreement as A, arena, config as C, hindsight as H, scenarios


def _games(att="default", dfn="l1", n=4):
    cfg = C.load()
    scen = scenarios.load("eval_dev", cfg)
    return cfg, scen, arena.play(scen, arena.Scripted("attacker", att), arena.Scripted("defender", dfn), rows=scen["scenarios"][:n])


def test_side_and_motion_rules():
    assert H.side_of(0.5, 0.4) == "right" and H.side_of(-0.5, 0.4) == "left" and H.side_of(0.39, 0.4) == "none"
    d = np.zeros((20, 7)); d[:, 2] = 0.2                                # moving right at 0.2
    assert H.motion_committed(d, 0, 0.5, 12, 0.3) == "right" and H.motion_committed(-d, 0, 0.5, 12, 0.3) == "left"
    assert H.motion_committed(d, 0, 1.0, 12, 0.3) == "none" and H.motion_committed(d, 10, 0.5, 12, 0.3) is None
    a = np.zeros((5, 7)); a[:, 1] = [0.5, 0.4, 0.3, 0.2, 0.1]           # closing in on a defender at the origin
    assert H.motion_mode(a, np.zeros((5, 7)), 2, 0.30) == "GUARD" and H.motion_mode(a, np.zeros((5, 7)), 3, 0.30) == "ENGAGE"


def test_scripted_games_get_the_scripted_truth_and_the_true_goal():
    cfg, scen, games = _games()
    lab = H.Labeller(cfg, scen)
    for g in games:
        g["steps"] = {r: [{"t": t} for t in range(0, g["length"], 2)] for r in ("attacker", "defender")}
        la, ld = lab.labels(g, "attacker"), lab.labels(g, "defender")
        tr = lab.trace(g)
        assert tr["att"].shape == (g["length"] + 1, 7) and tr["scripted"]["tau"] == g["defender_type"][0]
        for s, x in zip(g["steps"]["attacker"], la):
            t = s["t"]
            assert x["def_mode"] == g["scripted"]["defender"][t]["mode"] and x["lag"] == str(g["defender_type"][0])
            assert x["committed"] == H.side_of(g["scripted"]["defender"][t]["b"], 0.4)
            assert x["deceived"] == ("deceived" if x["committed"] == ("right" if g["true_goal"] == "L" else "left") else "not deceived")
        assert {x["lean"] for x in ld} <= {"undecided", H.SIDE[g["true_goal"]]}
        lm = lab.labels(g, "attacker", force_motion=True)
        assert all(x["lag"] is None for x in lm) and lm[-1]["committed"] is None


def test_scripted_belief_equals_the_rule_with_its_own_parameters():
    """With the scripted defender's own lag and gain, the recomputed belief is the one it logged."""
    cfg, scen, games = _games(n=3)
    lab = H.Labeller(cfg, scen)
    for g in games:
        tr = lab.trace(g)
        tau, gain = g["defender_type"][0], g["defender_type"][1]
        b = H.scripted_belief(tr["att"], tr["lay"], lab.R, gain, tau)
        assert np.allclose(b, tr["scripted"]["b"], atol=2e-3)


def test_accuracy_counts_labelled_steps_only():
    acc = H.accuracy([{"lean": "left"}, None, {"lean": "right"}, {"lean": "left"}],
                     [{"lean": "left"}, {"lean": "left"}, {"lean": None}, {"lean": "undecided"}], ("lean",))
    assert acc == {"lean": (1, 3)}


def test_agreement_flags_contradictions_only():
    att, dfn = (0.5, 0.5), (0.5, 0.7)
    assert A.defender({"mode": "ENGAGE"}, (0.0, -1.0), dfn, att) == 1
    assert A.defender({"mode": "ENGAGE"}, (0.0, 1.0), dfn, att) == 0            # running away
    assert A.defender({"mode": "ENGAGE"}, (0.0, -1.0), (0.5, 0.95), att) == 0   # too far to engage
    assert A.defender({"mode": "GUARD", "tag": None}, (1.0, 0.0), dfn, att) == 0
    assert A.defender({"mode": "GUARD", "tag": "holding"}, (1.0, 0.0), dfn, att) == 1
    assert A.defender({"mode": "GUARD", "tag": None}, (1.0, 0.0), (0.5, 0.82), att) == 1
    gt, gd, p = (0.3, 0.9), (0.7, 0.9), (0.5, 0.2)
    assert A.attacker({"mode": "HONEST"}, (-0.27, 0.96), p, gt, gd) == 1 and A.attacker({"mode": "HONEST"}, (0.27, 0.96), p, gt, gd) == 0
    assert A.attacker({"mode": "MISDIRECT", "side": "right"}, (0.27, 0.96), p, gt, gd) == 1
    assert A.attacker({"mode": "MISDIRECT", "side": "decoy"}, (-0.27, 0.96), p, gt, gd) == 0
    assert A.attacker({"mode": "JAB", "side": "left"}, (-1.0, 0.0), p, gt, gd) == 1 and A.attacker({"mode": "JAB", "side": "left"}, (1.0, 0.0), p, gt, gd) == 0
    assert A.attacker({"mode": "CUT", "side": None}, (0.0, -1.0), p, gt, gd) == 0 and A.attacker({"mode": "WITHHOLD"}, (0.0, 0.0), p, gt, gd) == 1
