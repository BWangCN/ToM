"""Phase 0, tasks 5 and 6: the simulator's interface, termination and determinism, and every scripted policy run as
a live opponent for 10 games. With --vla the two SFT checkpoints also play, through their action tokens, against
scripted opponents and against each other (one game at a time; the batched arena is phase 1).

python -m selfplay.audit.sim            # CPU
python -m selfplay.audit.sim --vla      # GPU
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter

import numpy as np

from .common import setup

SPLIT = "val"                 # scenario setups of the released validation split (simulator seeds 1,000,000 + index)
ATTACKER_KINDS = ("default", "feint_full", "far_only", "near_only", "honest_only")


def scripted_attacker(env, kind, seed):
    """Replace the env's scripted attacker (always kind 'default' in feint_def.env) by one of another kind.
    Call after reset. The existing classes are used as they are."""
    from feint_sim.attacker import Attacker, sample_style
    rng = np.random.default_rng([seed, 11])
    style = sample_style(rng, env.cfg, kind)
    env.att = Attacker(env.lay, env.cfg, style, rng, env.tom, (env.a[0], env.a[1]), kind=kind)
    env.style = style


def play(env, index, attacker, defender, attacker_kind=None, trace=False):
    """attacker: None = the env's scripted attacker, 'honest' = sprint at the true goal, or a policy with act().
    defender: 'l1' = the scenario's GreedyDefender, 'l2:<variant>', or a policy with act()."""
    from feint_def.env import scripted_policy
    from feint_def.l2_defender import VARIANTS, l2_policy
    from feint_sim.env import unit
    ao, do = env.reset(index)
    if attacker_kind and attacker_kind != "default":
        scripted_attacker(env, attacker_kind, env.setup["seed"])
    for p in (attacker, defender):
        if hasattr(p, "reset"):
            p.reset()
    d_act = (scripted_policy(env) if defender == "l1" else
             l2_policy(env, **VARIANTS[defender.split(":")[1]]) if isinstance(defender, str) else defender.act)
    states, h = [], hashlib.sha256()
    while not ao["done"]:
        if attacker is None:
            a = None
        elif attacker == "honest":
            a = unit(env.lay.G_true[0] - env.a[0], env.lay.G_true[1] - env.a[1])
        else:
            a = attacker.act(ao)
        ao, do = env.step_both(a, d_act(do), scripted_attacker=attacker is None)
        if trace:
            states.append((tuple(env.a), tuple(env.d)))
            h.update(ao["image"].tobytes())
    row = {"index": index, "outcome": ao["info"]["outcome"], "attacker_win": ao["info"]["outcome"] == "win",
           "length": ao["t"], "true_goal": ao["info"]["true_goal"], "defender_type": list(env.setup["defender_type"]),
           "honest_control": bool(env.style["honest_control"])}
    if trace:
        row["states"], row["image_hash"] = states, h.hexdigest()
    return row


class FixedActions:
    """A seeded random command sequence, the same on every replay."""

    def __init__(self, seed):
        self.seed = seed

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def act(self, obs):
        return self.rng.uniform(-1, 1, 2)


def summarize(rows):
    n = len(rows)
    return {"games": n, "attacker_wins": sum(r["attacker_win"] for r in rows),
            "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "mean_length_sim_steps": round(sum(r["length"] for r in rows) / n, 1)}


def main(argv=None):
    args, cfg, paths, run, say = setup("phase0-sim", argv=argv, extra={"--vla": dict(action="store_true"), 
                                                                        "--games": dict(type=int, default=10)})
    if args.vla:
        from .. import gpu
        gpu.pick(14000, cfg["machine"]["gpu_margin"], cfg["machine"]["gpus"], log=say)
    from feint_def.duel import DuelEnv
    from feint_sim.generate import is_control, resolve_combos
    env = DuelEnv(SPLIT)
    out = {}
    feint_idx = [i for i in range(400) if not is_control(env.cfg, i)]        # scripted attacker may feint
    control_idx = [i for i in range(400) if is_control(env.cfg, i)]          # honest-only controls
    N = args.games

    if not args.vla:
        c, d = env.cfg, env.cfg["defender"]
        out["facts"] = {
            "sim": {k: c["sim"][k] for k in ("dt", "max_steps", "r_goal", "r_cap", "kinematics")},
            "attacker_v_max": c["attacker"]["v_max"], "defender_v_max_base": d.get("v_max_base"),
            "outcomes": ["win", "loss_capture", "loss_decoy", "timeout"],
            "defender_grid": {k: d[k] for k in ("tau", "g", "rho", "depth", "law")},
            "defender_types": len(d["tau"]) * len(d["g"]) * len(d["rho"]) * len(d["depth"]) * len(d["law"]),
            "tau_g_combos": {s: resolve_combos(c, env.splits, s) for s in ("train", "test_id", "test_ood")},
            "attacker_lag_probs": c["attacker"]["lag_probs"], "attacker_kinds": list(ATTACKER_KINDS),
            "seed_offsets": {k: v["seed_offset"] for k, v in env.splits["splits"].items()},
            "split_sizes": {k: v["n"] for k, v in env.splits["splits"].items()}}
        say("facts", json.dumps(out["facts"]))

        # Determinism: the same scenario and the same actions, twice.
        det = []
        for i in feint_idx[:5]:
            for name, att, dfn in (("both external", FixedActions(i), FixedActions(i + 1)),
                                   ("scripted vs scripted L1", None, "l1"), ("scripted vs scripted L2", None, "l2:passive")):
                a, b = (play(env, i, att, dfn, trace=True) for _ in range(2))
                det.append({"index": i, "pair": name, "steps": a["length"],
                            "same_states": a["states"] == b["states"], "same_images": a["image_hash"] == b["image_hash"],
                            "same_outcome": a["outcome"] == b["outcome"]})
        out["determinism"] = {"runs": det, "all_identical": all(r["same_states"] and r["same_images"] and r["same_outcome"] for r in det)}
        say("determinism: all identical =", out["determinism"]["all_identical"], f"({len(det)} replayed games)")

        # Simulator time per step, rendering included (the model's observation is the rendered frame).
        t0, steps = time.time(), 0
        for i in feint_idx[:20]:
            steps += play(env, i, None, "l1")["length"]
        out["t_sim_per_step_s"] = (time.time() - t0) / steps
        say("t_sim per simulator step (both rule policies + render):", round(out["t_sim_per_step_s"] * 1e3, 2), "ms")

        # Each scripted policy as a live opponent, 10 games.
        live = {}
        for law in ("pure", "bearing"):
            idx = [i for i in feint_idx if env.reset(i) and env.setup["defender_type"][4] == law][:N]
            live[f"defender L1 law={law} vs scripted attacker"] = summarize([play(env, i, None, "l1") for i in idx])
        for v in ("passive", "bait", "both"):
            live[f"defender L2 {v} vs scripted attacker"] = summarize([play(env, i, None, f"l2:{v}") for i in feint_idx[:N]])
        for kind in ATTACKER_KINDS:
            live[f"attacker {kind} vs defender L1"] = summarize([play(env, i, None, "l1", attacker_kind=kind) for i in feint_idx[:N]])
        live["attacker default (honest control episodes) vs defender L1"] = summarize([play(env, i, None, "l1") for i in control_idx[:N]])
        live["attacker honest sprint vs defender L1"] = summarize([play(env, i, "honest", "l1") for i in feint_idx[:N]])
        out["scripted_live"] = live
        for k, v in live.items():
            say(k, json.dumps(v))
    else:
        import torch
        from .. import vla
        T, n_act = cfg["rollout"]["rollout_temperature"], cfg["model"]["n_action_steps"]
        pol = {}
        for role in ("attacker", "defender"):
            vlm, proc, tok, info = vla.load_vlm(paths[f"{role}_sft_ckpt"], attn=cfg["model"]["attn"])
            pol[role] = vla.TokenPolicy(vlm, proc, tok, info, role, T, cfg["model"]["max_new_tokens"][role], n_act)
        torch.manual_seed(args.seed)
        live = {}
        for name, att, dfn, kind in (("SFT attacker (tokens) vs defender L1", pol["attacker"], "l1", None),
                                     ("SFT attacker (tokens) vs defender L2 passive", pol["attacker"], "l2:passive", None),
                                     ("scripted attacker vs SFT defender (tokens)", None, pol["defender"], None),
                                     ("attacker honest sprint vs SFT defender (tokens)", "honest", pol["defender"], None),
                                     ("SFT attacker (tokens) vs SFT defender (tokens)", pol["attacker"], pol["defender"], None)):
            before = {r: (p.calls, p.malformed, p.tokens, p.seconds) for r, p in pol.items()}
            rows = [play(env, i, att, dfn, attacker_kind=kind) for i in feint_idx[:N]]
            s = summarize(rows)
            for r, p in pol.items():
                calls = p.calls - before[r][0]
                if calls:
                    s[r] = {"decision_steps": calls, "decision_steps_per_game": round(calls / N, 1),
                            "malformed": p.malformed - before[r][1],
                            "tokens_per_step": round((p.tokens - before[r][2]) / calls, 1),
                            "seconds_per_step_batch1": round((p.seconds - before[r][3]) / calls, 3)}
            live[name] = s
            say(name, json.dumps(s))
        out["vla_live"] = {"temperature": T, "n_action_steps": n_act, "max_new_tokens": cfg["model"]["max_new_tokens"], "matchups": live}
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
