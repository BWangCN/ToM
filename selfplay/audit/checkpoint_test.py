"""The SFT model and a trained learner checkpoint on eval_test_v2, through the trainer's own evaluation path
(32-bit weights, rollout temperature, the same scripted opponent, the same seed for both models).

python -m selfplay.audit.checkpoint_test --gpu 0 --out <file.json> \
    --job defender:feint_full:test-def-s32-lr1e6 --job attacker:l2_bait:test-att-s32-lr1e6

A job is role:scripted opponent:run name; the run's last.pt is the trained model. The output holds one row per
model with the win of every scenario, so the two models can be compared scenario by scenario.
"""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/selfplay/rerun.yaml")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--job", action="append", required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    import torch
    from .. import arena, config as C, hindsight as H, scenarios, stats, vla
    cfg = C.load(a.config)
    paths = C.check_paths(cfg)
    scen = scenarios.load(cfg["eval"]["test_set"], cfg)
    lab = H.Labeller(cfg, scen)
    n_act, res = cfg["model"]["n_action_steps"], []
    for job in a.job:
        role, kind, run = job.split(":")
        other = "defender" if role == "attacker" else "attacker"
        opp = arena.Scripted(other, kind)
        model = vla.load_vlm(paths[f"{role}_sft_ckpt"], device="cuda:0", dtype=torch.float32, attn=cfg["model"]["attn"])
        for tag in ("sft", "trained"):
            it = 0
            if tag != "sft":
                sd = torch.load(C.resolve(cfg["paths"]["output_root"]) / "runs" / run / "last.pt", map_location="cpu")
                it = sd["iteration"]
                model[0].load_state_dict(sd["model"])
                del sd
            pol = arena.TokenVLA(role, None, cfg["rollout"]["rollout_temperature"], cfg["model"]["max_new_tokens"][role], n_act,
                                 cfg["rollout"]["mask_action_block"], model=model, keep_inputs=False, name=f"{role}_{tag}")
            t0 = time.time()
            games = arena.play(scen, *((pol, opp) if role == "attacker" else (opp, pol)), n_act, 128, 0, rows=scen["scenarios"])
            s = stats.summarize(games)
            won = [g["attacker_win"] == (role == "attacker") for g in games]
            lo, hi = stats.wilson(sum(won), len(games))
            acc = {}
            for g in games:
                for f, (k, n) in H.accuracy([x["fields"] for x in g["steps"][role]], lab.labels(g, role), H.BELIEF_FIELDS[role]).items():
                    c = acc.setdefault(f, [0, 0]); c[0] += k; c[1] += n
            row = {"role": role, "opponent": kind, "run": run, "model": tag, "iteration": it, "games": len(games), "wins": sum(won),
                   "win_rate": sum(won) / len(games), "wilson95": [lo, hi], "malformed_rate": s[role]["malformed_rate"],
                   "belief_accuracy": {f: (k / n if n else None) for f, (k, n) in acc.items()},
                   "mean_length": s["mean_length_decision_steps"],
                   "outcomes": {o: sum(g["outcome"] == o for g in games) for o in sorted({g["outcome"] for g in games})},
                   "won_by_scenario": [bool(w) for w in won], "seconds": round(time.time() - t0, 1)}
            print(json.dumps({k: v for k, v in row.items() if k != "won_by_scenario"}), flush=True)
            res.append(row)
            json.dump(res, open(a.out, "w"))
        del model, pol
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
