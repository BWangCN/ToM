"""Diagnosis, part 2: both action paths of the SFT defender on the states of real games, all steps, split by the
defender's Decision and by attacker kind.

The phase-1 games of each scripted attacker kind against the SFT defender are replayed exactly (same scenario, the
recorded defender commands). At every decision step the defender's observation goes through the token path (greedy,
as it ran at temperature 0) and, with the same reasoning text, through the expert. There is no SFT target on these
states; the reference is the command the defender's teacher (the scripted L2 passive rule, run in shadow on the same
game) gives at that state, without its command noise.

python -m selfplay.diagnose.states --games 60
"""
from __future__ import annotations

import json

import numpy as np

from ..audit.common import setup

KINDS = ("default", "feint_full", "far_only", "near_only", "honest_only", "honest_sprint")
SOURCES = {"token": "p1-token-T0-eval_test", "expert": "p1-expert-eval_test"}


def replay(env, game, kind):
    """-> list of dict(t, obs, teacher command (clean), teacher mode) at the game's decision steps."""
    from .. import arena
    env.reset(game["index"])
    a_act = arena.Scripted("attacker", kind).start(env)
    teacher = arena.Scripted("defender", "l2_passive").start(env)
    out, traj = [], [arena._state(env.d)]
    for t, cmd in enumerate(game["cmd"]["defender"]):
        teacher(env)                                    # in shadow: it reads the game, its command is not executed
        if t % 2 == 0:
            out.append({"t": t, "obs": env.observe()[1], "teacher": list(teacher.info["clean"]),
                        "teacher_mode": teacher.info["def_mode"]})
        a = a_act(env) if a_act else None
        env.step_both(a, cmd, scripted_attacker=a is None)
        traj.append(arena._state(env.d))
    # The recorded commands are rounded to 5 decimals, so the replay may differ from the record in the third decimal (0.02 is the limit; positions are in arena units of 1).
    dev = float(np.abs(np.asarray(traj) - np.asarray(game["traj"]["defender"])).max()) if len(traj) == len(game["traj"]["defender"]) else float("inf")
    assert env.outcome == game["outcome"] and dev < 0.02, f"replay differs from the recorded game (max deviation {dev})"
    return out


def main(argv=None):
    args, cfg, paths, run, say = setup("diagnose-states", need_mib=15000, argv=argv, extra={
        "--games": dict(type=int, default=60), "--batch": dict(type=int, default=48), "--k": dict(type=int, default=2)})
    import torch
    from .. import arena, config as C, scenarios, vla
    from .paths import TwoPaths, clip_unit
    torch.manual_seed(args.seed)
    tp = TwoPaths("defender", paths, cfg)
    scen = scenarios.load("eval_test", cfg)
    env = arena.make_env(scen)
    runs = C.resolve(cfg["paths"]["output_root"]) / "runs"
    rows = []
    for src, rd in SOURCES.items():
        for kind in KINDS:
            games = [json.loads(l) for l in open(runs / rd / "games" / f"{kind}__sft_def.jsonl")][: args.games]
            states = []
            for g in games:
                for s, rec in zip(replay(env, g, kind), g["steps"]["defender"]):
                    assert s["t"] == rec["t"]
                    states.append({**s, "seed": g["seed"], "win": g["attacker_win"], "rec": rec, "length": g["length"]})
            for b0 in range(0, len(states), args.batch):
                st = states[b0:b0 + args.batch]
                prompt = vla.batch_from_obs(tp.proc, [s["obs"] for s in st], tp.vlm.device, tp.vlm.dtype)
                items = tp.split(prompt)
                full = tp.token_full(prompt)
                sel = [i for i, f in enumerate(full) if f["cot_len"] is not None]
                exp = np.full((len(st), args.k, 8, 2), np.nan)
                if sel:
                    pre = tp.join([items[i] for i in sel], [full[i]["ids"][: full[i]["cot_len"]].to(tp.vlm.device) for i in sel])
                    exp[sel] = tp.expert_chunk(pre, args.k)
                for i, (s, f) in enumerate(zip(st, full)):
                    p = f["parse"]
                    rows.append({"source": src, "kind": kind, "seed": s["seed"], "t": s["t"], "length": s["length"],
                                 "attacker_win": s["win"], "teacher": clip_unit(s["teacher"]).tolist(),
                                 "teacher_mode": s["teacher_mode"], "malformed": bool(p["malformed"]),
                                 "mode": (p["fields"] or {}).get("mode"), "lean": (p["fields"] or {}).get("lean"),
                                 "token": None if p["malformed"] else p["chunk"], "expert": exp[i].tolist(),
                                 "same_as_recorded": f["text"] == s["rec"]["text"]})
            say(f"{src} states, attacker {kind}: {len(games)} games, {len(states)} decision steps")
    json.dump(rows, open(run / "states.json", "w"))
    say("peak GPU memory", round(torch.cuda.max_memory_allocated() / 2**20), "MiB")
    say("wrote", run / "states.json")


if __name__ == "__main__":
    main()
