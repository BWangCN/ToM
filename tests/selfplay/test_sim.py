"""The simulator replays exactly from a scenario and a fixed action sequence (assumption A2)."""
from selfplay.audit.sim import FixedActions, play


def test_same_scenario_same_actions_same_game():
    from feint_def.duel import DuelEnv
    env = DuelEnv("val")
    for att, dfn in ((FixedActions(3), FixedActions(4)), (None, "l1"), (None, "l2:passive")):
        a, b = (play(env, 7, att, dfn, trace=True) for _ in range(2))
        assert a["states"] == b["states"] and a["image_hash"] == b["image_hash"] and a["outcome"] == b["outcome"]
        assert a["outcome"] in ("win", "loss_capture", "loss_decoy", "timeout")


def test_scripted_attacker_kinds_run_live():
    from feint_def.duel import DuelEnv
    from selfplay.audit.sim import ATTACKER_KINDS
    env = DuelEnv("val")
    for kind in ATTACKER_KINDS:
        assert play(env, 6, None, "l1", attacker_kind=kind)["length"] > 0
