"""Self-play in rounds (brief section 9). One role learns for a turn of N_ITERS iterations against frozen opponents
drawn from the other role's pool; the learner is then saved as the next version of its role. A round is two turns.

python -m selfplay.rounds --config <yaml> --name sp1 [--rounds 2 --iters 20 --S 32 --G 8]
python -m selfplay.rounds ... --resume          # continue OUTPUT_ROOT/runs/<name> where it stopped

Pool of a role: its versions v0 (the SFT checkpoint), v1, ... and the scripted policies of the training set. In each
iteration pool_scripted_frac of the scenario groups play a scripted opponent (one type per group, drawn uniformly) and
the other groups play one neural opponent: the latest version with probability pool_latest_prob, otherwise an older
version drawn uniformly.

Files of a run: pool/<role>_v<k>.pt (weights in bf16, what an opponent loads), learner_<role>.pt (32-bit weights,
optimizer and iteration, written after every iteration; a role's next turn continues from it), progress.json,
metrics.jsonl, log.txt. Each turn runs in its own process, so the memory of one turn is gone before the next.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

from . import config as C
from . import gpu

OTHER = {"attacker": "defender", "defender": "attacker"}
SANITY_OPPONENT = {"attacker": "l2_bait", "defender": "feint_full"}     # the fixed opponents of the phase-3 runs


def schedule(first, n_rounds):
    """[(round, role)] in the order the turns run."""
    return [(r, role) for r in range(1, n_rounds + 1) for role in (first, OTHER[first])]


def plan_iteration(S, scripted_frac, kinds, n_versions, latest_prob, rng):
    """Opponents of one iteration. -> ({group: scripted kind}, neural version). n_versions counts v0."""
    n_scr = min(S - 1, int(round(scripted_frac * S))) if S > 1 else 0
    scripted = {k: rng.choice(list(kinds)) for k in sorted(rng.sample(range(S), n_scr))}
    latest = n_versions - 1
    version = latest if latest == 0 or rng.random() < latest_prob else rng.randrange(latest)
    return scripted, version


def prune(versions, keep):
    """Versions to delete so that at most `keep` stay: v0 and the latest always stay, the oldest others go first."""
    v = sorted(versions)
    return v[1:-1][: max(0, len(v) - keep)] if len(v) > 2 else []


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None, help="iterations per turn")
    ap.add_argument("--first", default=None, choices=("attacker", "defender"))
    ap.add_argument("--S", type=int, default=None); ap.add_argument("--G", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    cfg = C.load(a.config)
    sp, tc = cfg["selfplay"], cfg["train"]
    for k in ("S", "G"):
        if getattr(a, k):
            sp[k] = getattr(a, k)
    sp["credit_mode"] = "split"
    n_iters, n_rounds, first = a.iters or sp["n_iters"], a.rounds or sp["n_rounds"], a.first or sp["first_learner"]
    paths = C.check_paths(cfg)
    run = C.resolve(cfg["paths"]["output_root"]) / "runs" / a.name
    if not (a.resume and run.exists()):
        C.start_run(a.name, cfg, a.seed, run=run)
    (run / "pool").mkdir(exist_ok=True)
    log = open(run / "log.txt", "a")

    def say(*x):
        line = " ".join(str(v) for v in x)
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    pfile = run / "progress.json"
    progress = json.load(open(pfile)) if pfile.exists() else {"attacker": 0, "defender": 0}
    vpath = lambda role, k: run / "pool" / f"{role}_v{k}.pt"
    versions = lambda role: sorted(int(p.stem.rsplit("_v", 1)[1]) for p in (run / "pool").glob(f"{role}_v*.pt"))
    todo = [(r, role) for r, role in schedule(first, n_rounds) if not (progress[role] >= r * n_iters and vpath(role, r).exists())]
    if not todo:
        say("all turns are done")
        return
    rnd, role = todo[0]
    other, target = OTHER[role], rnd * n_iters
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    dev, side = gpu.pick_two(tc["need_mib_learner"], tc["need_mib_frozen"], cfg["machine"]["gpu_margin"], cfg["machine"]["gpus"], say)

    import torch
    import yaml
    from . import agreement as A, arena, hindsight as H, scenarios, stats, vla
    from .trainer import Learner, prepare, summarize_records

    opp_cfg = yaml.safe_load(open(C.REPO_ROOT / "configs" / "selfplay" / "opponents.yaml"))
    kinds = opp_cfg["attacker"]["train"] if other == "attacker" else opp_cfg["defender"]["families"]

    # the frozen neural opponent: one bf16 model of the other role, whose weights are swapped between versions
    opp_model = vla.load_vlm(paths[f"{other}_sft_ckpt"], device=side, attn=cfg["model"]["attn"])
    if not vpath(other, 0).exists():
        torch.save({k: v.cpu() for k, v in opp_model[0].state_dict().items()}, vpath(other, 0))
    loaded = [0]

    def neural(k):
        if loaded[0] != k:
            opp_model[0].load_state_dict(torch.load(vpath(other, k), map_location="cpu"))
            loaded[0] = k
        return arena.TokenVLA(other, None, cfg["rollout"]["opponent_temperature"], cfg["model"]["max_new_tokens"][other],
                              cfg["model"]["n_action_steps"], cfg["rollout"]["mask_action_block"], model=opp_model,
                              name=f"{other}_v{k}")

    lstate = run / f"learner_{role}.pt"
    learner = Learner(cfg, paths, role, dev, side, lstate if lstate.exists() else None)
    assert learner.iteration == progress[role], (learner.iteration, progress)
    if not vpath(role, 0).exists():
        learner.save_version(vpath(role, 0))
    say(f"run {run} | round {rnd} | learner {role} at iteration {learner.iteration}, turn ends at {target} | "
        f"pool[{other}] versions {versions(other)} + scripted {kinds}")
    pair = lambda pol, opp: (pol, opp) if role == "attacker" else (opp, pol)
    won = lambda g: g["attacker_win"] == (role == "attacker")
    n_act, bs, S, Gn = cfg["model"]["n_action_steps"], cfg["rollout"]["batch_size"], sp["S"], sp["G"]
    dev_scen = scenarios.load(cfg["eval"].get("dev_set", "eval_dev"), cfg)
    dev_rows = dev_scen["scenarios"][: a.eval_n] if a.eval_n else dev_scen["scenarios"]
    dev_lab = H.Labeller(cfg, dev_scen)
    train_lab = H.Labeller(cfg, scenarios.training(cfg, [0]))
    metrics = open(run / "metrics.jsonl", "a")

    def write(row):
        say(json.dumps(row))
        metrics.write(json.dumps(row) + "\n"); metrics.flush()

    def evaluate(tag):
        """eval_dev against the other role's v0, its latest version, and the fixed scripted opponent of phase 3."""
        latest = versions(other)[-1]
        opps = [("v0", lambda: neural(0))] + ([(f"v{latest}", lambda: neural(latest))] if latest else []) \
            + [(SANITY_OPPONENT[role], lambda: arena.Scripted(other, SANITY_OPPONENT[role]))]
        val = learner.sft_val_loss()
        for name, make in opps:
            t0 = time.time()
            games = arena.play(dev_scen, *pair(learner.policy(keep_inputs=False), make()), n_act, 128, a.seed, rows=dev_rows)
            s = stats.summarize(games)
            wins = sum(won(g) for g in games)
            lo, hi = stats.wilson(wins, len(games))
            acc = {}
            for g in games:
                for f, (k, n) in H.accuracy([x["fields"] for x in g["steps"][role]], dev_lab.labels(g, role), H.BELIEF_FIELDS[role]).items():
                    c = acc.setdefault(f, [0, 0]); c[0] += k; c[1] += n
            cs = [c for g in games for c in A.game_agreement(g, role) if c is not None]
            write({"eval": tag, "round": rnd, "role": role, "iteration": learner.iteration, "opponent": name, "games": len(games),
                   "win_rate": wins / len(games), "wilson95": [lo, hi], "malformed_rate": s[role]["malformed_rate"],
                   "belief_accuracy": {f: (k / n if n else None) for f, (k, n) in acc.items()},
                   "agreement_rate": sum(cs) / max(1, len(cs)), "mean_length_decision_steps": s["mean_length_decision_steps"],
                   "outcomes": {o: sum(g["outcome"] == o for g in games) for o in sorted({g["outcome"] for g in games})},
                   "sft_val_loss": val, "seconds": round(time.time() - t0, 1)})

    if learner.iteration == target - n_iters:
        evaluate("turn start")
    stopped = False
    while learner.iteration < target:
        it, t0 = learner.iteration, time.time()
        scen = scenarios.training(cfg, [a.seed * 100000 + it * S + k for k in range(S)])
        scripted, version = plan_iteration(S, sp["pool_scripted_frac"], kinds, len(versions(other)), sp["pool_latest_prob"],
                                           random.Random(f"{a.seed}-{role}-{it}"))
        version = versions(other)[version]
        parts = [(f"v{version}", [k for k in range(S) if k not in scripted], lambda: neural(version))]
        for kind in sorted(set(scripted.values())):
            parts.append((kind, [k for k in scripted if scripted[k] == kind], lambda kind=kind: arena.Scripted(other, kind)))
        games, group_of, by_opp = [], [], {}
        for j, (name, groups, make) in enumerate(parts):
            if not groups:
                continue
            rows = [scen["scenarios"][k] for k in groups for _ in range(Gn)]
            part = arena.play(scen, *pair(learner.policy(), make()), n_act, bs, a.seed * 1000 + it * 10 + j, rows=rows)
            games += part
            group_of += [k for k in groups for _ in range(Gn)]
            key = "scripted" if name in kinds else ("latest" if version == versions(other)[-1] else "older")
            c = by_opp.setdefault(key, [0, 0]); c[0] += sum(won(g) for g in part); c[1] += len(part)
        t_roll = time.time() - t0
        recs = prepare(games, role, learner.tok, learner.info, train_lab, cfg, group_of, run=a.name)
        roll = summarize_records(recs, role)
        roll["neural_opponent"] = f"{other}_v{version}"
        roll["scripted_groups"] = {str(k): v for k, v in scripted.items()}
        roll["win_rate_by_opponent"] = {k: {"win_rate": w / n, "games": n} for k, (w, n) in by_opp.items()}
        upd = learner.update(recs, seed=a.seed * 1000 + it)
        learner.save(run / f"learner_{role}.tmp")
        os.replace(run / f"learner_{role}.tmp", lstate)
        progress[role] = learner.iteration
        json.dump(progress, open(pfile, "w"))
        write({"round": rnd, "role": role, "iteration": it, "rollout": roll, "update": upd, "seconds_rollout": round(t_roll, 1),
               "seconds_total": round(time.time() - t0, 1),
               "peak_gib": [round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(torch.cuda.device_count())]})
        if roll["malformed_rate"] > sp["malformed_stop"]:
            say(f"malformed rate {roll['malformed_rate']:.4f} of the training games is above malformed_stop {sp['malformed_stop']}: stopping")
            stopped = True
            break
        if upd["l_kl"] > sp["kl_stop"]:
            say(f"KL {upd['l_kl']:.3f} nats per token is above kl_stop {sp['kl_stop']}: stopping")
            stopped = True
            break
        if learner.iteration % a.eval_every == 0 and learner.iteration < target:
            evaluate(f"iteration {learner.iteration}")
    if stopped:
        sys.exit(3)
    evaluate("turn end")
    learner.save_version(run / "pool" / f"{role}_v{rnd}.tmp")
    os.replace(run / "pool" / f"{role}_v{rnd}.tmp", vpath(role, rnd))
    for k in prune(versions(role), sp["pool_max_versions"]):
        vpath(role, k).unlink()
    say(f"round {rnd}: {role} saved as v{rnd}")
    log.close(); metrics.close()
    if len(todo) > 1:                                   # the next turn in a fresh process
        if visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
        os.execv(sys.executable, [sys.executable, "-m", "selfplay.rounds"] + [x for x in argv if x != "--resume"] + ["--resume"])
    print("all turns are done", flush=True)


if __name__ == "__main__":
    main()
