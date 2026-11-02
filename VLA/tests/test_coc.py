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


def test_jab_side_is_lateral_sign_of_action():
    s = next(x for x in _val_samples(3000) if x["mode"] == "JAB")
    assert coc.decision_side(s) == ("left" if s["action"][0] < 0 else "right")
    assert coc.parse_coc(coc.build_coc(s))["side"] == coc.decision_side(s)


def test_parser_tolerates_missing_because():
    p = coc.parse_coc("Decision: HONEST\nDefender: none, not deceived, lag ~2, GUARD, cut unsafe")
    assert p["decision"] == "HONEST" and p["side"] is None and p["because"] is None and p["defender"]["lag"] == 2
