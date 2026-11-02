import gzip, json
from feint_cr2 import coc, paths


def _val_samples(n=400):
    out = []
    with gzip.open(paths.DATASET_ROOT / "samples/val.jsonl.gz", "rt") as f:
        for line in f:
            out.append(json.loads(line))
            if len(out) == n:
                break
    return out


def test_build_has_three_lines_and_parses_back():
    for s in _val_samples():
        text = coc.build_coc(s)
        lines = text.split("\n")
        assert len(lines) == 3 and lines[0].startswith("Decision: ") and lines[1].startswith("Defender: ") and lines[2].startswith("Because: ")
        p = coc.parse_coc(text)
        assert p["decision"] == s["mode"]
        assert p["defender"]["committed"] == {"L": "left", "R": "right", "none": "none"}[s["tom"]["def_committed_side"]]
        assert p["defender"]["deceived"] == bool(s["tom"]["def_deceived"])
        assert p["defender"]["lag"] == int(s["tom"]["tau_hat"])
        assert p["defender"]["mode"] == s["tom"]["def_mode_hat"]
        assert p["defender"]["cut_safe"] == bool(s["tom"]["cut_now_safe"])
        assert p["because"] == s["reasoning"]


def test_sides_come_from_intent_params():
    import json
    for mode, key in (("JAB", "side"), ("CUT", "pass_side"), ("MISDIRECT", "side")):
        s = next(x for x in _val_samples(6000) if x["mode"] == mode)
        rec = next(json.loads(l) for l in open(paths.DATASET_ROOT / "episodes/val" / s["episode_id"] / "states.jsonl")
                   if json.loads(l)["t"] == s["t"])
        side = coc.decision_side(s, rec["intent"])
        expect = rec["intent"]["params"].get(key)
        assert side == ({"L": "left", "R": "right"}[expect] if expect else None)
        assert coc.parse_coc(coc.build_coc(s, rec["intent"]))["side"] == side


def test_fallback_without_intent_uses_action_sign():
    s = next(x for x in _val_samples(3000) if x["mode"] == "JAB")
    assert coc.decision_side(s) == ("left" if s["action"][0] < 0 else "right")


def test_parser_tolerates_missing_because():
    p = coc.parse_coc("Decision: HONEST\nDefender: none, not deceived, lag ~2, GUARD, cut unsafe")
    assert p["decision"] == "HONEST" and p["side"] is None and p["because"] is None and p["defender"]["lag"] == 2
