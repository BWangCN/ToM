"""Phase 0 format checks for the checkpoints of the output-order rerun (brief section 15, 2026-12-03).

Per role: the reordered SFT targets all parse with the opponent line first; the output length and MAX_NEW_TOKENS;
the stage-2 checkpoint holds the same VLM weights as stage 1; and on validation prompts, at temperature 0, at the
rollout setting (temperature and action-block mask from the config) and at 0.5 without the mask: malformed rate,
share written in the new order, where the first fault falls, the probability mass the mask removes, and how often
the greedy Decision and belief fields equal the SFT target's.

python -m selfplay.audit.format_rerun --config configs/selfplay/rerun.yaml
"""
from __future__ import annotations

import json
from collections import Counter

from .common import ROLES, pct, setup, val_examples
from .malformed import first_fault


def main(argv=None):
    args, cfg, paths, run, say = setup("phase0-format-rerun", need_mib=14000, argv=argv, extra={
        "--n": dict(type=int, default=512), "--sft-sample": dict(type=int, default=20000)})
    import torch
    from feint_cr2 import data as D
    from feint_cr2.model import FeintVLA
    from .. import grammar as G
    from .. import vla
    T, mask = cfg["rollout"]["rollout_temperature"], cfg["rollout"]["mask_action_block"]
    out = {}
    for role in ROLES:
        vlm, proc, tok, info = vla.load_vlm(paths[f"{role}_sft_ckpt"], attn=cfg["model"]["attn"])
        s = {"checkpoint": str(paths[f"{role}_sft_ckpt"])}
        train = D.CachedDataset(paths[f"sft_data_{role}"])
        items = train.items[:: max(1, len(train) // args.sft_sample)]
        lens, order, bad = [], Counter(), 0
        for e in items:
            n0 = int((e["labels"] != D.IGNORE).nonzero()[0])
            text = tok.decode(e["input_ids"][n0:], skip_special_tokens=False)
            body = text[: text.index(G.TRAJ_END) + len(G.TRAJ_END)]
            lens.append(len(tok(body, add_special_tokens=False)["input_ids"]))
            p = G.parse(role, body)
            bad += p["malformed"]
            order[p["order"]] += 1
        s["sft_targets"] = {"read": len(items), "grammar_misses": bad, "line_order": dict(order),
                            "output_tokens": {"p50": pct(lens, 50), "p99": pct(lens, 99), "max": max(lens)},
                            "max_new_tokens_from_p99": pct(lens, 99) + 16, "max_new_tokens_config": cfg["model"]["max_new_tokens"][role]}
        say(role, "SFT targets", json.dumps(s["sft_targets"]))

        ex = val_examples(D.CachedDataset(paths[f"sft_val_{role}"], proc), args.n)
        max_new = cfg["model"]["max_new_tokens"][role]
        s["generation"] = {}
        for name, temp, m in (("T0", 0.0, False), (f"T{T:g}" + ("+mask" if mask else ""), T, mask), ("T0.5", 0.5, False)):
            reasons, faults, order, removed, agree = Counter(), Counter(), Counter(), [], Counter()
            for k in range(0, len(ex), 128):
                b = vla.batch_from_cache(ex[k:k + 128], tok.pad_token_id, "cuda", torch.bfloat16)
                res = vla.generate(vlm, b, info, temp, max_new, seed=args.seed + k, mask_actions=m)
                for i, d in enumerate(vla.decode(tok, res, role)):
                    n, p = int(res["length"][i]), d["parse"]
                    reasons[p["reason"] or "ok"] += 1
                    order[p["order"]] += 1
                    if p["malformed"]:
                        faults[first_fault(res["ids"][i, :n].tolist(), info, cfg["model"]["n_action_tokens"])] += 1
                    if "mask_removed" in res:
                        removed.append(float(res["mask_removed"][i, :n].sum()))
                    if name == "T0" and not p["malformed"]:
                        e = ex[k + i]
                        n0 = int((e["labels"] != D.IGNORE).nonzero()[0])
                        tgt = tok.decode(e["input_ids"][n0:], skip_special_tokens=False)
                        tf = G.parse(role, tgt[: tgt.index(G.TRAJ_END) + len(G.TRAJ_END)])["fields"]
                        for f in tf:
                            if f not in ("because", "conf", "dist"):
                                agree[f, p["fields"][f] == tf[f]] += 1
            row = {"n": len(ex), "malformed_rate": 1 - reasons["ok"] / len(ex), "reasons": dict(reasons),
                   "line_order": {str(k): v for k, v in order.items()}, "first_fault": dict(faults.most_common())}
            if removed:
                row["mask_removed_mass_per_step"] = {"mean": sum(removed) / len(removed), "p99": pct(removed, 99), "max": max(removed)}
            if agree:
                row["greedy_field_equals_sft"] = {f: round(agree[f, True] / (agree[f, True] + agree[f, False]), 4)
                                                  for f in dict.fromkeys(k[0] for k in agree)}
            s["generation"][name] = row
            say(role, name, json.dumps(row))
        other = FeintVLA.from_pretrained(str(paths[f"{role}_expert_ckpt"]), attn_implementation=cfg["model"]["attn"])
        sd = other.vlm.state_dict()
        s["expert_vlm_max_abs_diff_vs_stage1"] = max(float((p.detach().float().cpu() - sd[n].float()).abs().max())
                                                     for n, p in vlm.named_parameters())
        say(role, "stage-2 VLM against stage-1 VLM, max abs difference:", s["expert_vlm_max_abs_diff_vs_stage1"])
        out[role] = s
        del vlm, other
        torch.cuda.empty_cache()
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
