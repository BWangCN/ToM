"""How large the gradient of each loss term is at the start of training (diagnostic for the phase-3 report).
With gradient clipping at grad_clip, the term with the largest gradient decides the direction of the update.

python -m selfplay.audit.grad_terms --config configs/selfplay/rerun.yaml --role attacker --opponent scripted:l1
"""
from __future__ import annotations

import json

from .common import setup


def main(argv=None):
    args, cfg, paths, run, say = setup("phase3-grad-terms", argv=argv, extra={
        "--role": dict(required=True), "--opponent": dict(required=True), "--S": dict(type=int, default=4),
        "--G": dict(type=int, default=8), "--minibatches": dict(type=int, default=8)})
    from .. import gpu
    tc = cfg["train"]
    dev, side = gpu.pick_two(tc["need_mib_learner"] + 10000, tc["need_mib_frozen"], cfg["machine"]["gpu_margin"], cfg["machine"]["gpus"], say)
    import random
    import numpy as np
    import torch
    from .. import arena, hindsight as H, losses as L, scenarios
    from ..trainer import Learner, prepare
    role, other = args.role, "attacker" if args.role == "defender" else "defender"
    learner = Learner(cfg, paths, role, dev, side)
    if args.opponent.startswith("scripted:"):
        opp = arena.Scripted(other, args.opponent.split(":", 1)[1])
    else:
        opp = arena.TokenVLA(other, paths[f"{other}_sft_ckpt"], cfg["rollout"]["opponent_temperature"], cfg["model"]["max_new_tokens"][other],
                             cfg["model"]["n_action_steps"], cfg["rollout"]["mask_action_block"], cfg["model"]["attn"], device=side)
    scen = scenarios.training(cfg, list(range(900000, 900000 + args.S)))
    rows = [r for r in scen["scenarios"] for _ in range(args.G)]
    pol = learner.policy()
    games = arena.play(scen, *((pol, opp) if role == "attacker" else (opp, pol)), cfg["model"]["n_action_steps"], 64, args.seed, rows=rows)
    recs = prepare(games, role, learner.tok, learner.info, H.Labeller(cfg, scen), cfg, [k for k in range(args.S) for _ in range(args.G)])
    random.Random(args.seed).shuffle(recs)
    params = [p for p in learner.vlm.parameters()]
    ds, mb = learner.sft_examples(), tc["minibatch_size"]

    def grad_of(loss):
        learner.opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.cat([p.grad.flatten() for p in params if p.grad is not None]).float()
        return g

    rowsout = []
    for j in range(args.minibatches):
        part = recs[j * mb:(j + 1) * mb]
        d = learner.vlm.device
        with torch.no_grad():
            old = learner._score(learner.vlm, part)["logp"].float()
        adv = torch.cat([torch.full((len(r["ids"]),), float(r["adv"])) for r in part]).to(d)
        cm = torch.cat([torch.tensor(r["choice"]) for r in part]).to(d)
        sc = learner._score(learner.vlm, part)
        g_choice = grad_of(L.choice_loss(sc["logp"], old, adv, cm, tc["clip_eps"]))
        del sc
        terms, n_lab = [], sum(len(r["label_pos"]) for r in part)
        g_belief = None
        if n_lab:
            same = [r for r in part if r["label_pos"] and not r["rel_changed"]]
            ch = [r for r in part if r["rel_changed"]]
            tot = 0
            for group, key in ((same, "ids"), (ch, "rel_ids")):
                if group:
                    s2 = learner._score(learner.vlm, group, ids_key=key, temperature=1.0, mask=False)
                    pos, i = [], 0
                    for r in group:
                        pos += [i + k for k in r["label_pos"]]
                        i += len(r[key])
                    tot = tot + (-s2["logp_plain"][torch.tensor(pos, device=d)].sum() / n_lab)
            g_belief = grad_of(tc["belief_weight"] * tot)
        g_sft = grad_of(tc["sft_weight"] * learner.sft_loss([ds[random.Random(j).randrange(len(ds))]]))
        row = {"choice": float(g_choice.norm()), "belief": float(g_belief.norm()) if g_belief is not None else 0.0, "sft": float(g_sft.norm())}
        total = g_choice + (g_belief if g_belief is not None else 0) + g_sft
        row["total"] = float(total.norm())
        row["cos_choice_total"] = float(torch.dot(g_choice, total) / (g_choice.norm() * total.norm() + 1e-12))
        row["label_tokens"], row["choice_tokens"] = n_lab, int(cm.sum())
        rowsout.append(row)
        say(json.dumps(row))
        del g_choice, g_belief, g_sft, total
    out = {"role": role, "opponent": args.opponent, "minibatches": rowsout,
           "median": {k: float(np.median([r[k] for r in rowsout])) for k in ("choice", "belief", "sft", "total", "cos_choice_total")}}
    say("median", json.dumps(out["median"]))
    json.dump(out, open(run / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
