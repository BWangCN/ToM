"""Training of one role against a frozen opponent (brief section 8: the sanity run; section 9 builds on it).

python -m selfplay.train --config configs/selfplay/rerun.yaml --role attacker --opponent scripted:l1 --name sanity-att
python -m selfplay.train ... --resume            # continue OUTPUT_ROOT/runs/<name> from its last iteration

Each iteration: S training scenarios x G games against the opponent, hindsight labels and credit, one update.
The learner (weights, optimizer, iteration) is saved after every iteration, so a run that a neighbour's job pushes
out of memory resumes where it stopped. Evaluation: eval_dev against the same opponent, before training and every
--eval-every iterations.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import config as C
from . import gpu


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--role", required=True, choices=("attacker", "defender"))
    ap.add_argument("--opponent", required=True, help="scripted:<kind or family> | sft")
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--arm", default=None, choices=("split", "shared"))
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--S", type=int, default=None); ap.add_argument("--G", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = C.load(a.config)
    if a.arm:
        cfg["selfplay"]["credit_mode"] = a.arm
    for k in ("S", "G"):
        if getattr(a, k):
            cfg["selfplay"][k] = getattr(a, k)
    paths = C.check_paths(cfg)
    run = C.resolve(cfg["paths"]["output_root"]) / "runs" / a.name
    if not (a.resume and run.exists()):
        C.start_run(a.name, cfg, a.seed, run=run)
    log = open(run / "log.txt", "a")

    def say(*x):
        line = " ".join(str(v) for v in x)
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    tc, sp = cfg["train"], cfg["selfplay"]
    dev, side = gpu.pick_two(tc["need_mib_learner"], tc["need_mib_frozen"], cfg["machine"]["gpu_margin"], cfg["machine"]["gpus"], say)
    import torch
    from . import arena, hindsight as H, scenarios, stats
    from .trainer import Learner, prepare, summarize_records

    role, other = a.role, "defender" if a.role == "attacker" else "attacker"
    state = run / "last.pt"
    learner = Learner(cfg, paths, role, dev, side, state if (a.resume and state.exists()) else None)
    say(f"run {run} | role {role} | opponent {a.opponent} | arm {sp['credit_mode']} | iteration {learner.iteration}")
    if a.opponent.startswith("scripted:"):
        opp = arena.Scripted(other, a.opponent.split(":", 1)[1])
    else:
        opp = arena.TokenVLA(other, paths[f"{other}_sft_ckpt"], cfg["rollout"]["opponent_temperature"], cfg["model"]["max_new_tokens"][other],
                             cfg["model"]["n_action_steps"], cfg["rollout"]["mask_action_block"], cfg["model"]["attn"], device=side)
    pair = lambda pol: (pol, opp) if role == "attacker" else (opp, pol)
    n_act, bs = cfg["model"]["n_action_steps"], cfg["rollout"]["batch_size"]
    dev_scen = scenarios.load(cfg["eval"].get("dev_set", "eval_dev"), cfg)
    dev_rows = dev_scen["scenarios"][: a.eval_n] if a.eval_n else dev_scen["scenarios"]
    dev_lab = H.Labeller(cfg, dev_scen)
    train_lab = H.Labeller(cfg, scenarios.training(cfg, [0]))
    iters = a.iters or sp["sanity_iters"]
    metrics = open(run / "metrics.jsonl", "a")
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(run / "tb"))
    except Exception:
        tb = None

    def evaluate(tag):
        t0 = time.time()
        games = arena.play(dev_scen, *pair(learner.policy(keep_inputs=False)), n_act, 128, a.seed, rows=dev_rows)
        s = stats.summarize(games)
        wins = sum(g["attacker_win"] == (role == "attacker") for g in games)
        lo, hi = stats.wilson(wins, len(games))
        acc = {}
        for g in games:
            for f, (k, n) in H.accuracy([x["fields"] for x in g["steps"][role]], dev_lab.labels(g, role), H.BELIEF_FIELDS[role]).items():
                c = acc.setdefault(f, [0, 0]); c[0] += k; c[1] += n
        from . import agreement as A
        cs = [c for g in games for c in A.game_agreement(g, role) if c is not None]
        row = {"eval": tag, "iteration": learner.iteration, "games": len(games), "win_rate": wins / len(games), "wilson95": [lo, hi],
               "malformed_rate": s[role]["malformed_rate"], "belief_accuracy": {f: (k / n if n else None) for f, (k, n) in acc.items()},
               "belief_labelled": {f: n for f, (k, n) in acc.items()}, "agreement_rate": sum(cs) / max(1, len(cs)),
               "mean_length_decision_steps": s["mean_length_decision_steps"],
               "outcomes": {o: sum(g["outcome"] == o for g in games) for o in sorted({g["outcome"] for g in games})},
               "length_by_result": {k: (sum(x) / len(x) if x else None) for k, x in
                                    (("won", [len(g["steps"][role]) for g in games if g["attacker_win"] == (role == "attacker")]),
                                     ("lost", [len(g["steps"][role]) for g in games if g["attacker_win"] != (role == "attacker")]))},
               "sft_val_loss": learner.sft_val_loss(),
               "seconds": round(time.time() - t0, 1)}
        say(json.dumps(row))
        metrics.write(json.dumps(row) + "\n"); metrics.flush()
        if tb:
            tb.add_scalar("eval/win_rate", row["win_rate"], learner.iteration)
            tb.add_scalar("eval/sft_val_loss", row["sft_val_loss"], learner.iteration)
        return row

    if learner.iteration == 0:
        evaluate("sft")
    S, Gn = sp["S"], sp["G"]
    while learner.iteration < iters:
        it, t0 = learner.iteration, time.time()
        scen = scenarios.training(cfg, [a.seed * 100000 + it * S + k for k in range(S)])
        rows = [r for r in scen["scenarios"] for _ in range(Gn)]
        group_of = [k for k in range(S) for _ in range(Gn)]
        games = arena.play(scen, *pair(learner.policy()), n_act, bs, a.seed * 1000 + it, rows=rows)
        t_roll = time.time() - t0
        recs = prepare(games, role, learner.tok, learner.info, train_lab, cfg, group_of, run=a.name)
        roll = summarize_records(recs, role)
        upd = learner.update(recs, seed=a.seed * 1000 + it)
        row = {"iteration": it, "rollout": roll, "update": upd, "seconds_rollout": round(t_roll, 1),
               "seconds_total": round(time.time() - t0, 1), "peak_gib": [round(torch.cuda.max_memory_allocated(d) / 2**30, 1)
                                                                          for d in range(torch.cuda.device_count())]}
        say(json.dumps(row))
        metrics.write(json.dumps(row) + "\n"); metrics.flush()
        if tb:
            for k in ("l_choice", "l_belief", "l_kl", "l_sft", "grad_norm"):
                tb.add_scalar(f"train/{k}", upd[k], it)
            tb.add_scalar("rollout/win_rate", roll["win_rate"], it)
            tb.add_scalar("rollout/malformed_rate", roll["malformed_rate"], it)
        learner.save(run / "last.tmp")
        os.replace(run / "last.tmp", state)                       # a checkpoint after every iteration
        if upd["l_kl"] > sp["kl_stop"]:
            say(f"KL {upd['l_kl']:.3f} nats per token is above kl_stop {sp['kl_stop']}: stopping")
            break
        if learner.iteration % a.eval_every == 0 or learner.iteration == iters:
            evaluate(f"iteration {learner.iteration}")
    learner.save_version(run / "final_bf16.pt")
    say("done")


if __name__ == "__main__":
    main()
