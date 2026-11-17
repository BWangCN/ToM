from pathlib import Path

from feint_def import coc
from feint_def.labels import PROMPT, defender_steps
from feint_def.env import DefenderEnv, scripted_policy
from feint_def.evaluate import check_against_dataset, run
from feint_pi05.paths import DATASET_ROOT


def test_coc_roundtrip():
    for mode, b, law in (("GUARD", -0.49, "pure"), ("GUARD", 0.02, "bearing"), ("ENGAGE", 0.8, "bearing"), ("ENGAGE", -0.1, "pure")):
        text = coc.build_coc(mode, b, 4, 0.37, 0.30, law, 0.5)
        lines = text.split("\n")
        assert len(lines) == 3 and lines[0].startswith("Decision: ") and lines[1].startswith("Attacker: ") and lines[2].startswith("Because: ")
        p = coc.parse_coc(text)
        assert p["decision"] == mode and p["attacker"]["lag"] == 4 and p["attacker"]["lean"] == coc.lean(b)
        assert p["attacker"]["range"] == "far" and abs(p["attacker"]["conf"] - abs(b)) < 0.006


def test_labels_match_logged_mode_and_noise():
    import math
    res, agree, n = [], 0, 0
    for ep in sorted((Path(DATASET_ROOT) / "episodes/val").glob("ep*"))[:20]:
        _, rows = defender_steps(ep)
        for r in rows:
            n += 1
            agree += r["mode"] == r["mode_logged"]
            res += [r["action_noisy"][k] - r["action"][k] for k in (0, 1)]
    assert agree == n
    std = math.sqrt(sum(x * x for x in res) / len(res))
    assert 0.04 < std < 0.06            # sigma_cmd = 0.05
    assert "orange robot" in PROMPT and "LEFT" not in PROMPT and "RIGHT" not in PROMPT


def test_scripted_defender_reproduces_dataset_episodes():
    rows = run("scripted", split="val", indices=[0, 1, 2, 3, 4, 5])
    chk = check_against_dataset(rows, "val")
    assert chk["compared"] >= 4 and chk["agree"] == chk["compared"]


def test_obs_is_defender_side():
    env = DefenderEnv("val")
    obs = env.reset(0)
    assert obs["instruction"] == PROMPT and obs["image"].shape == (256, 256, 3)
    assert obs["state"][:2] == [env.d[0], env.d[1]]
    obs = env.step(scripted_policy(env)(obs))
    assert obs["t"] == 1 and obs["info"]["attacker_mode"] is not None
