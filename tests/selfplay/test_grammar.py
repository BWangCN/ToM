from selfplay import grammar as G

ACT = "".join(f"<i{k}>" for k in range(16))
ATT = ("Decision: JAB left\nDefender: right, deceived, lag ~3, ENGAGE, cut safe\n"
       "Because: Stay on the jab; the window is open by 2 steps.")
DEF = ("Decision: GUARD left (holding)\nAttacker: leaning left 0.67, close 0.20, seen ~4 steps late, "
       "thinks I guard right, bait off\nBecause: It is within reach, but it still has a cut to the left open.")


def frame(coc, act=ACT):
    return f"{G.COT_START}{coc}{G.COT_END}{G.TRAJ_START}{act}{G.TRAJ_END}"


def test_attacker_fields_and_spans():
    p = G.parse("attacker", frame(ATT))
    assert not p["malformed"]
    f = p["fields"]
    assert (f["mode"], f["side"], f["committed"], f["deceived"], f["lag"], f["def_mode"], f["cut"]) == \
        ("JAB", "left", "right", "deceived", "3", "ENGAGE", "safe")
    a, b = p["spans"]["committed"]
    assert p["coc"][a:b] == "right"
    assert "side" in p["spans"] and p["action_ids"] == list(range(16))


def test_attacker_decision_without_side():
    p = G.parse("attacker", frame(ATT.replace("JAB left", "HONEST")))
    assert not p["malformed"] and p["fields"]["side"] is None and "side" not in p["spans"]


def test_defender_fields():
    f = G.parse("defender", frame(DEF))["fields"]
    assert (f["mode"], f["side"], f["tag"], f["lean"], f["thinks_i_guard"], f["bait"]) == \
        ("GUARD", "left", "holding", "left", "right", "off")
    f = G.parse("defender", frame(DEF.replace("GUARD left (holding)", "ENGAGE")))["fields"]
    assert f["mode"] == "ENGAGE" and f["side"] is None and f["tag"] is None


def test_malformed_reasons():
    assert G.parse("attacker", ATT)["reason"] == "frame"
    assert G.parse("attacker", frame(ATT, ACT[:-5]))["reason"] == "action"            # 15 action tokens
    assert G.parse("attacker", frame(ATT, ACT.replace("<i3>", "<i300>")))["reason"] == "action"
    assert G.parse("attacker", frame(ATT) + "more")["reason"] == "trailing"
    assert G.parse("attacker", frame(ATT.replace("lag ~3", "lag three")))["reason"] == "coc"
    assert G.parse("attacker", frame(ATT.replace("JAB", "DANCE")))["reason"] == "coc"
    assert G.parse("defender", frame(ATT))["reason"] == "coc"                           # the other role's text
    assert G.parse("attacker", frame(ATT.replace("Because", "<i7>Because")))["malformed"]


def test_action_decoding_matches_the_sft_quantiser():
    import numpy as np
    from feint_cr2.action_space import dequantize, quantize
    rng = np.random.default_rng(0)
    chunk = rng.uniform(-1, 1, (8, 2))
    ids = quantize(chunk)
    assert np.allclose(G.dequantize(ids), dequantize(ids))
    assert np.abs(np.asarray(G.dequantize(ids)) - chunk).max() <= 1 / 255 + 1e-9
    assert G.parse("attacker", frame(ATT, "".join(f"<i{k}>" for k in ids)))["chunk"] == G.dequantize(ids)


def test_both_line_orders_parse_to_the_same_fields():
    from selfplay import sft_order as S
    att = "Decision: CUT right\nDefender: left, deceived, lag ~3, ENGAGE, cut safe\nBecause: It has bought the fake."
    dfn = ("Decision: GUARD left (hedged)\nAttacker: leaning left 0.49, far 0.52, seen ~4 steps late, thinks I guard left, "
           "bait off\nBecause: It can still cut.")
    for role, coc in (("attacker", att), ("defender", dfn)):
        f1, s1 = G.parse_coc(role, coc)
        new = S.reorder(coc)
        f2, s2 = G.parse_coc(role, new)
        assert f1 == f2 and f1 is not None
        assert G.line_order(coc) == "decision_first" and G.line_order(new) == "opponent_first"
        for k, (a, b) in s2.items():
            assert new[a:b] == f2[k]
        order = sorted((k for k in s2), key=lambda k: s2[k][0])
        assert tuple(order) == tuple(k for k in G.FIELDS_OPPONENT_FIRST[role] if k in s2)
        text = f"{G.COT_START}{new}{G.COT_END}{G.TRAJ_START}{'<i7>' * 16}{G.TRAJ_END}"
        p = G.parse(role, text)
        assert not p["malformed"] and p["order"] == "opponent_first"
    assert G.parse_coc("attacker", "Defender: left, deceived, lag ~3, ENGAGE, cut safe\nBecause: x")[0] is None
