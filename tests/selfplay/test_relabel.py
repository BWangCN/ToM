"""Token spans and the relabelled sequence, with the real tokenizer (CPU)."""
import pytest

from selfplay import grammar as G, records as R, trainer as T


@pytest.fixture(scope="module")
def tok_info():
    from feint_cr2 import data as D
    _, tok = D.load_processor()
    ids = {k: tok.convert_tokens_to_ids(v) for k, v in (("traj_start", G.TRAJ_START), ("traj_end", G.TRAJ_END), ("cot_end", G.COT_END))}
    return tok, {"i0": tok.convert_tokens_to_ids("<i0>"), "ids": ids}


def _rec(tok, info, role, coc):
    text = f"{G.COT_START}{coc}{G.COT_END}{G.TRAJ_START}{'<i7>' * 16}{G.TRAJ_END}"
    ids = tok(text, add_special_tokens=False)["input_ids"]
    p = G.parse(role, text)
    return {"ids": ids, "malformed": False, "fields": p["fields"], "spans": R.token_spans(tok, ids, p, info)}


DEF = "Attacker: leaning undecided 0.05, far 0.58, seen ~5 steps late, thinks I guard none, bait off\nDecision: GUARD undecided\nBecause: I hold the line."
ATT = "Defender: none, not deceived, lag ~4, ENGAGE, cut unsafe\nDecision: HONEST\nBecause: Straight on."


def test_spans_point_at_the_field_tokens(tok_info):
    tok, info = tok_info
    r = _rec(tok, info, "defender", DEF)
    dec = lambda f: tok.decode(r["ids"][slice(*r["spans"][f])])
    assert dec("lean").strip() == "undecided" and dec("mode").strip() == "GUARD" and dec("side").strip() == "undecided"
    assert r["spans"]["lean"][0] < r["spans"]["mode"][0] and r["spans"]["action"][1] - r["spans"]["action"][0] == 16


def test_relabel_replaces_only_the_labelled_values(tok_info):
    tok, info = tok_info
    r = _rec(tok, info, "defender", DEF)
    ids, pos, changed = T.relabel(tok, info, "defender", r, {"lean": "left"})
    assert changed and [tok.decode([ids[k]]) for k in pos] == [" left"]
    assert tok.decode(ids).replace("leaning left", "leaning undecided") == tok.decode(r["ids"])
    ids, pos, changed = T.relabel(tok, info, "defender", r, {"lean": "undecided"})
    assert not changed and ids == r["ids"] and pos == list(range(*r["spans"]["lean"]))
    assert T.relabel(tok, info, "defender", r, {"lean": None}) == (r["ids"], [], False)
    a = _rec(tok, info, "attacker", ATT)
    ids, pos, changed = T.relabel(tok, info, "attacker", a, {"committed": "left", "deceived": "deceived", "lag": "2", "def_mode": "ENGAGE"})
    assert changed and "".join(tok.decode([ids[k]]) for k in pos) == " left deceived2 ENGAGE"
    assert "Defender: left, deceived, lag ~2, ENGAGE, cut unsafe\nDecision: HONEST" in tok.decode(ids)
