"""Phase 2 reproduction test (brief section 7): play a few SFT-against-SFT games on the token path with the rollout
setting of the config, build the rollout records of both roles, and recompute the stored log-probabilities with one
teacher-forced pass. Gate: mean absolute difference below 0.01 nats per token and no token above 0.1.

Two measurements per role:
  bf16   the rollout as it runs (16-bit weights and arithmetic) against a 16-bit teacher-forced pass;
  fp32   the same observations sampled again and scored with 32-bit weights and no autocast. This isolates the
         code path (prompt, image, token order, temperature, mask, cache) from 16-bit rounding: if fp32 passes and
         bf16 does not, 16-bit arithmetic alone exceeds the limits (the brief asks for that to be reported).

python -m selfplay.audit.reproduction --config configs/selfplay/rerun.yaml
"""
from __future__ import annotations

import json

from .common import setup


def main(argv=None):
    args, cfg, paths, run, say = setup("phase2-reproduction", need_mib=13000, argv=argv, extra={
        "--games": dict(type=int, default=24), "--n": dict(type=int, default=100), "--n32": dict(type=int, default=48)})
    from .. import arena, records, scenarios
    scen = scenarios.load(cfg["eval"].get("dev_set", "eval_dev"), cfg)
    rows = scen["scenarios"][: args.games]
    r, n_act, mx = cfg["rollout"], cfg["model"]["n_action_steps"], cfg["model"]["max_new_tokens"]
    T, mask = r["rollout_temperature"], r["mask_action_block"]
    pol = {x: arena.TokenVLA(x, paths[f"{x}_sft_ckpt"], T, mx[x], n_act, mask, cfg["model"]["attn"], keep_inputs=True)
           for x in ("attacker", "defender")}
    games = arena.play(scen, pol["attacker"], pol["defender"], n_act, r["batch_size"], args.seed, rows=rows)
    out = {"temperature": T, "mask": mask, "games": len(games)}
    for role, p in pol.items():
        recs = records.from_games(games, role, p.tok, p.info, T, mask, run=run.name)
        res = records.reproduce(p.vlm, p.proc, p.tok, p.info, recs, args.n, args.seed)
        res.update(records_total=len(recs), malformed=sum(x["malformed"] for x in recs),
                   passes=bool(res["mean_abs"] < 0.01 and res["max_abs"] <= 0.1))
        out[role] = {"bf16": res}
        say(role, "bf16", json.dumps(res))
        # the same code path in 32-bit arithmetic
        import numpy as np
        import torch
        from .. import vla
        v32, proc, tok, info = vla.load_vlm(paths[f"{role}_sft_ckpt"], dtype=torch.float32, attn="sdpa")
        d = []
        for k in range(0, min(args.n32, len(recs)), 16):
            b = vla.batch_from_obs(proc, [x["obs"] for x in recs[k:k + 16]], v32.device, v32.dtype)
            g = vla.generate(v32, b, info, T, mx[role], seed=args.seed + k, mask_actions=mask, autocast=False)
            ids = [g["ids"][i, : int(g["length"][i])].tolist() for i in range(g["ids"].shape[0])]
            old = np.concatenate([g["logp"][i, : int(g["length"][i])].numpy() for i in range(g["ids"].shape[0])])
            with torch.no_grad():
                new = vla.score(v32, b, ids, info, T, mask, tok.pad_token_id)["logp"].float().cpu().numpy()
            d.append(np.abs(new - old))
        d = np.concatenate(d)
        out[role]["fp32"] = {"tokens": int(len(d)), "mean_abs": float(d.mean()), "max_abs": float(d.max()),
                             "passes": bool(d.mean() < 0.01 and d.max() <= 0.1)}
        say(role, "fp32", json.dumps(out[role]["fp32"]))
        del v32
        torch.cuda.empty_cache()
        ok = [x for x in recs if not x["malformed"]][0]
        say(role, "example spans:", {f: p.tok.decode(ok["ids"][a:b]) for f, (a, b) in ok["spans"].items() if f != "because"})
    json.dump(out, open(run / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
