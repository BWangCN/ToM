"""Phase 3 unit tests that need the model (brief section 8): KL test, ratio test, frozen test, plus the measured
peak memory and time of one small update. The mask, credit and arm tests are in tests/selfplay/test_losses.py.

python -m selfplay.audit.trainer_checks --config configs/selfplay/rerun.yaml --role defender
"""
from __future__ import annotations

import hashlib
import json

from .common import setup


def digest(model):
    import torch
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().to(torch.float32).cpu().numpy().tobytes())
    return h.hexdigest()


def main(argv=None):
    args, cfg, paths, run, say = setup("phase3-trainer-checks", argv=argv, extra={
        "--role": dict(default="defender"), "--S": dict(type=int, default=2), "--G": dict(type=int, default=4)})
    from .. import gpu
    tc = cfg["train"]
    dev, side = gpu.pick_two(tc["need_mib_learner"], tc["need_mib_frozen"], cfg["machine"]["gpu_margin"], cfg["machine"]["gpus"], say)
    import torch
    from .. import arena, hindsight as H, scenarios
    from ..trainer import Learner, prepare, summarize_records
    role, other = args.role, "attacker" if args.role == "defender" else "defender"
    out = {"role": role}
    for arm in ("split", "shared"):
        cfg["selfplay"]["credit_mode"] = arm
        learner = Learner(cfg, paths, role, dev, side)
        opp = arena.TokenVLA(other, paths[f"{other}_sft_ckpt"], cfg["rollout"]["opponent_temperature"], cfg["model"]["max_new_tokens"][other],
                             cfg["model"]["n_action_steps"], cfg["rollout"]["mask_action_block"], cfg["model"]["attn"], device=side)
        scen = scenarios.training(cfg, list(range(args.S)))
        rows = [r for r in scen["scenarios"] for _ in range(args.G)]
        group_of = [k for k in range(args.S) for _ in range(args.G)]
        pol = learner.policy()
        games = arena.play(scen, *((pol, opp) if role == "attacker" else (opp, pol)), cfg["model"]["n_action_steps"], 64, args.seed, rows=rows)
        recs = prepare(games, role, learner.tok, learner.info, H.Labeller(cfg, scen), cfg, group_of)
        before = {"reference": digest(learner.ref), "opponent": digest(opp.vlm), "learner": digest(learner.vlm)}
        torch.cuda.reset_peak_memory_stats()
        upd = learner.update(recs, seed=args.seed)
        after = {"reference": digest(learner.ref), "opponent": digest(opp.vlm), "learner": digest(learner.vlm)}
        adv_per_game = {}
        for r in recs:
            adv_per_game.setdefault(r["game"], set()).add(round(float(r["adv"]), 9))
        res = {"rollout": summarize_records(recs, role), "update": upd,
               "kl_test": {"first_minibatch_kl": upd["first_minibatch"]["l_kl"], "passes": upd["first_minibatch"]["l_kl"] < 1e-4},
               "ratio_test": {"first_minibatch_max_abs_log_ratio": upd["first_minibatch"]["ratio_dev"],
                              "passes": upd["first_minibatch"]["ratio_dev"] < 0.0488},      # |log rho| < log 1.05
               "frozen_test": {"reference_unchanged": before["reference"] == after["reference"],
                               "opponent_unchanged": before["opponent"] == after["opponent"],
                               "learner_changed": before["learner"] != after["learner"]},
               "arm_test": {"every_token_of_a_game_same_advantage": all(len(v) == 1 for v in adv_per_game.values())} if arm == "shared" else None,
               "peak_gib": [round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(torch.cuda.device_count())],
               "peak_reserved_gib": [round(torch.cuda.max_memory_reserved(d) / 2**30, 1) for d in range(torch.cuda.device_count())]}
        out[arm] = res
        say(arm, json.dumps(res))
        del learner, opp, pol
        torch.cuda.empty_cache()
    json.dump(out, open(run / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
