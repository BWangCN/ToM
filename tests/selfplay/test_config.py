import pytest
import yaml

from selfplay import config as C
from selfplay import gpu
from selfplay import grammar as G

SECTION_11 = {
    "selfplay": ["credit_mode", "G", "S", "n_iters", "n_rounds", "first_learner", "pool_scripted_frac",
                 "pool_latest_prob", "pool_max_versions", "sanity_iters", "kl_stop"],
    "rollout": ["rollout_temperature", "opponent_temperature", "top_k", "top_p", "repetition_penalty", "batch_size"],
    "model": ["max_new_tokens", "n_action_steps"],
    "labels": ["predict_horizon_s"],
    "train": ["minibatch_size", "clip_eps", "belief_weight", "kl_weight", "sft_weight", "sft_minibatch_frac",
              "w_acc", "w_agr", "lr", "warmup_iters", "grad_clip"],
    "eval": ["eval_dev", "eval_test"],
    "seeds": ["eval_min", "eval_max", "train_min"],
}


def test_every_section_11_setting_is_in_the_yaml():
    cfg = C.load()
    for sec, keys in SECTION_11.items():
        for k in keys:
            assert k in cfg[sec], f"{sec}.{k}"
    assert (cfg["rollout"]["top_k"], cfg["rollout"]["top_p"], cfg["rollout"]["repetition_penalty"]) == (0, 1.0, 1.0)


def test_overrides_and_paths():
    cfg = C.load(overrides={"selfplay": {"G": 4}})
    assert cfg["selfplay"]["G"] == 4 and cfg["selfplay"]["S"] == 8
    assert C.resolve("VLA").is_absolute() and C.resolve("/tmp") == C.resolve("/tmp")
    bad = C.load(overrides={"paths": {"attacker_sft_ckpt": "no/such/checkpoint"}})
    with pytest.raises(FileNotFoundError, match="attacker_sft_ckpt"):
        C.check_paths(bad)


def test_seed_rule():
    cfg = C.load()
    assert C.check_seed(99_999, "eval", cfg) == 99_999
    with pytest.raises(ValueError):
        C.check_seed(3_999, "eval", cfg)          # the SFT training seeds
    assert C.check_seed(10_000_000, "train", cfg) == 10_000_000
    for seed, kind in ((100_000, "eval"), (3_000_399, "train"), (5, "train"), (5, "test")):
        with pytest.raises(ValueError):
            C.check_seed(seed, kind, cfg)


def test_schema_map_covers_the_grammar():
    sm = yaml.safe_load(open(C.resolve(C.load()["paths"]["schema_map"])))
    for role in ("attacker", "defender"):
        fields = sm[role]["fields"]
        assert list(fields) == list(G.FIELDS[role])                     # same fields, same order as the parser
        for name, f in fields.items():
            assert f["role"] in ("belief", "decision", "action", "other"), name
            if f["role"] == "belief":
                assert f.get("values") and f.get("label_rule"), name
        assert sm[role]["action"] == {"role": "action", "tokens": G.N_ACTION_TOKENS}
        assert any(f["role"] == "belief" for f in fields.values()) and any(f["role"] == "decision" for f in fields.values())


def test_gpu_choice_keeps_the_margin():
    gpus = gpu.parse("0, 100000, 143771\n1, 38000, 143771\n2, 106000, 143771\n")
    assert [g["free_mib"] for g in gpus] == [43771, 105771, 37771]
    assert gpu.choose(gpus, 40000) == 1
    assert gpu.choose(gpus, 36000, allowed=[0, 2]) == 0                 # 43771 >= 36000 * 1.2
    assert gpu.choose(gpus, 40000, allowed=[0, 2]) is None              # 43771 <  40000 * 1.2
    assert gpu.choose(gpus, 100000) is None
