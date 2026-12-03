"""Phase 1 baseline matrix (brief section 6, task 6, and section 15): attacker win rate of the SFT attacker against
the SFT defender, the SFT attacker against each scripted defender, and each scripted attacker against the SFT defender.

python -m selfplay.baseline --path token --temperature 0 --set eval_test
python -m selfplay.baseline --path token --temperature 0.7 --mask --matchups sft_att__sft_def sft_att__l1 default__sft_def
python -m selfplay.baseline --path expert --set test_id_released --matchups sft_att__l1 default__sft_def sft_att__sft_def
python -m selfplay.baseline --path scripted --set eval_test            # scripted against scripted, no GPU
python -m selfplay.baseline ... --resume <run directory>               # skip the matchups already written there

--path token   stage-1 checkpoints acting through their 16 action tokens (how every VLA acts in training)
--path expert  stage-2 checkpoints, VLM reasoning + flow-matching expert, with the settings of the reported numbers
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import arena, config as C, gpu, scenarios, stats

SFT_A, SFT_D = "sft_att", "sft_def"
DUEL = f"{SFT_A}__{SFT_D}"


def matchups(path):
    if path == "scripted":
        return [f"{a}__{d}" for a in arena.ATTACKER_KINDS + ("honest_sprint",) for d in arena.DEFENDER_FAMILIES]
    return ([DUEL] + [f"{SFT_A}__{d}" for d in arena.DEFENDER_FAMILIES]
            + [f"{a}__{SFT_D}" for a in arena.ATTACKER_KINDS + ("honest_sprint",)])


def breakdown(games):
    out = {"by_true_goal": stats.subset(games, lambda g: g["true_goal"]),
           "by_rho": stats.subset(games, lambda g: g["defender_type"][2])}
    if games[0]["defender"] != SFT_D:          # the scripted defender's own parameters
        out["by_held_out_combo"] = stats.subset(games, lambda g: "held_out" if g["held_out_defender"] else "train")
        out["by_tau"] = stats.subset(games, lambda g: g["defender_type"][0])
        out["by_law"] = stats.subset(games, lambda g: g["defender_type"][4])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--path", choices=("token", "expert", "scripted"), required=True)
    ap.add_argument("--temperature", type=float, default=None, help="token path; default rollout.rollout_temperature")
    ap.add_argument("--mask", action="store_true", help="token path: rollout.mask_action_block")
    ap.add_argument("--no-mask", action="store_true", help="token path: no action-block mask, whatever the config says")
    ap.add_argument("--set", default="eval_test")
    ap.add_argument("--n", type=int, default=None, help="first n scenarios only (smoke runs)")
    ap.add_argument("--matchups", nargs="*", default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--need-mib", type=int, default=16000, help="expected peak GPU memory of this job")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    cfg = C.load(a.config)
    paths = C.check_paths(cfg)
    T = a.temperature if a.temperature is not None else cfg["rollout"]["rollout_temperature"]
    mask = (a.mask or cfg["rollout"]["mask_action_block"]) and not a.no_mask
    label = {"token": f"token-T{T:g}" + ("-mask" if mask else ""), "expert": "expert", "scripted": "scripted"}[a.path]
    name = f"phase1-baseline-{label}-{a.set}{a.tag}"
    run = Path(a.resume) if a.resume and Path(a.resume).exists() else C.start_run(name, cfg, a.seed, run=a.resume)
    (run / "games").mkdir(exist_ok=True)
    log = open(run / "log.txt", "a")

    def say(*x):
        line = " ".join(str(v) for v in x)
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    say("run directory", run, "| path", label, "| set", a.set, "| seed", a.seed)
    todo = a.matchups or matchups(a.path)
    todo = [m for m in todo if not (run / "games" / f"{m}.summary.json").exists()]
    if a.path != "scripted" and todo:
        i, gpus = gpu.pick(a.need_mib, cfg["machine"]["gpu_margin"], cfg["machine"]["gpus"], log=say)
        json.dump({"picked": i, "gpus": gpus, "need_mib": a.need_mib}, open(run / "gpu.json", "w"), indent=1)
    scen = scenarios.load(a.set, cfg)
    rows = scen["scenarios"][: a.n] if a.n else scen["scenarios"]
    n_act, mx = cfg["model"]["n_action_steps"], cfg["model"]["max_new_tokens"]
    envs = [arena.make_env(scen) for _ in rows]
    models = {}

    def model(role):
        if role not in models:
            if a.path == "token":
                models[role] = arena.TokenVLA(role, paths[f"{role}_sft_ckpt"], T, mx[role], n_act, mask, cfg["model"]["attn"])
            else:
                e = cfg["expert"]
                models[role] = arena.ExpertVLA(role, paths[f"{role}_expert_ckpt"], n_act, e["temperature"], e["top_p"],
                                               e["max_generation_length"], cfg["model"]["attn"])
        return models[role]

    for m in todo:
        an, dn = m.split("__")
        att = model("attacker") if an == SFT_A else arena.Scripted("attacker", an)
        dfn = model("defender") if dn == SFT_D else arena.Scripted("defender", dn)
        t0, last = time.time(), [0.0]

        def progress(done, n, sec):
            if sec - last[0] > 60:
                last[0] = sec
                say(f"  {m}: {done}/{n} games finished, {sec:.0f} s")

        games = arena.play(scen, att, dfn, n_act, a.batch_size, a.seed, envs=envs, rows=rows, progress=progress)
        s = stats.summarize(games)
        s.update(matchup=m, path=label, set=a.set, seed=a.seed, seconds=round(time.time() - t0, 1),
                 model_seconds={r: round(p.seconds, 1) for r, p in models.items()}, breakdown=breakdown(games))
        for p in models.values():
            p.seconds = 0.0
        with open(run / "games" / f"{m}.jsonl", "w") as f:
            f.writelines(json.dumps(g) + "\n" for g in games)
        json.dump(s, open(run / "games" / f"{m}.summary.json", "w"), indent=1)      # written last: marks the matchup done
        say(f"{m}: attacker win {s['attacker_win_rate']:.3f} [{s['wilson95'][0]:.3f}, {s['wilson95'][1]:.3f}] n={s['games']}"
            f" | {s['mean_length_decision_steps']:.1f} decision steps | malformed "
            + ", ".join(f"{r} {s[r]['malformed_rate']:.4f}" for r in ("attacker", "defender") if r in s)
            + f" | {s['seconds']:.0f} s")
    if a.path != "scripted":
        import torch
        say("peak GPU memory", round(torch.cuda.max_memory_allocated() / 2**20), "MiB")
    say("done")


if __name__ == "__main__":
    main()
