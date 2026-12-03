import pytest

from selfplay import sft_order as S
from selfplay import grammar as G

ATT = "Decision: CUT right\nDefender: left, deceived, lag ~3, ENGAGE, cut safe\nBecause: It has bought the fake.\nSecond line."
DEF = "Decision: GUARD left (hedged)\nAttacker: leaning left 0.49, far 0.52, seen ~4 steps late, thinks I guard left, bait off\nBecause: It can still cut."


def test_reorder_moves_only_the_opponent_line():
    a = S.reorder(ATT)
    assert a == "Defender: left, deceived, lag ~3, ENGAGE, cut safe\nDecision: CUT right\nBecause: It has bought the fake.\nSecond line."
    assert S.reorder(DEF).split("\n")[0].startswith("Attacker: leaning left") and S.reorder(DEF).split("\n")[1] == "Decision: GUARD left (hedged)"
    assert sorted(S.reorder(DEF)) == sorted(DEF)
    with pytest.raises(ValueError):
        S.reorder(a)                                   # already reordered


def test_reorder_output_keeps_the_frame_and_the_action_block():
    text = f"{G.COT_START}{ATT}{G.COT_END}{G.TRAJ_START}<i1><i2>{G.TRAJ_END}<|im_end|>\n"
    out = S.reorder_output(text)
    assert out.startswith(G.COT_START + "Defender: ") and out.endswith(f"{G.COT_END}{G.TRAJ_START}<i1><i2>{G.TRAJ_END}<|im_end|>\n")
