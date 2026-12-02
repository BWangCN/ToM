"""Phase 0 follow-up to task 2: how often the token path breaks the output grammar as a function of the sampling
temperature, and where the first off-grammar token falls. Full-softmax sampling (no top-k / top-p) except the last
row, which is the setting of the SFT evaluations (temperature 0.6, top-p 0.98) for reference.

python -m selfplay.audit.malformed
"""
from __future__ import annotations

import json
from collections import Counter

from .common import ROLES, setup, val_examples

SETTINGS = [(0.0, 1.0), (0.3, 1.0), (0.5, 1.0), (0.7, 1.0), (0.85, 1.0), (1.0, 1.0), (0.6, 0.98), (1.0, 0.98)]


def first_fault(ids, info, n_action):
    """Where a malformed sequence first leaves the frame, from the token ids alone."""
    i0, s = info["i0"], info["ids"]
    is_act = lambda v: i0 <= v < i0 + 256
    special = set(s.values())
    if not ids or ids[0] != s["cot_start"]:
        return "no cot_start"
    k = 1
    while k < len(ids) and ids[k] != s["cot_end"]:
        if is_act(ids[k]):
            return "action token inside the reasoning"
        if ids[k] in special:
            return "special token inside the reasoning"
        k += 1
    if k == len(ids):
        return "reasoning never closed"
    if k + 1 >= len(ids) or ids[k + 1] != s["traj_start"]:
        return "no traj_start after the reasoning"
    block = ids[k + 2:]
    for j, v in enumerate(block):
        if v == s["traj_end"]:
            return "ok frame" if j == n_action and j == len(block) - 1 else f"wrong action count"
        if not is_act(v):
            return "non-action token inside the action block"
    return "action block never closed"


def main(argv=None):
    args, cfg, paths, run, say = setup("phase0-malformed", need_mib=14000, argv=argv, extra={"--n": dict(type=int, default=512)})
    import torch
    from feint_cr2 import data as D
    from .. import vla
    out = {}
    for role in ROLES:
        vlm, proc, tok, info = vla.load_vlm(paths[f"{role}_sft_ckpt"], attn=cfg["model"]["attn"])
        max_new = cfg["model"]["max_new_tokens"][role]
        ex = val_examples(D.CachedDataset(paths[f"sft_val_{role}"], proc), args.n)
        rows = []
        for temp, top_p in SETTINGS:
            reasons, faults, tail = Counter(), Counter(), []
            for k in range(0, len(ex), 128):
                b = vla.batch_from_cache(ex[k:k + 128], tok.pad_token_id, "cuda", torch.bfloat16)
                res = vla.generate(vlm, b, info, temp, max_new, seed=args.seed + k, top_p=top_p)
                for i, d in enumerate(vla.decode(tok, res, role)):
                    n = int(res["length"][i])
                    reasons[d["parse"]["reason"] or "ok"] += 1
                    if d["parse"]["malformed"]:
                        faults[first_fault(res["ids"][i, :n].tolist(), info, cfg["model"]["n_action_tokens"])] += 1
                    tail.append(float(res["logp"][i, :n].min()))
            row = {"temperature": temp, "top_p": top_p, "n": len(ex), "malformed_rate": 1 - reasons["ok"] / len(ex),
                   "reasons": dict(reasons), "first_fault": dict(faults.most_common())}
            rows.append(row)
            say(role, json.dumps(row))
        out[role] = rows
        del vlm
        torch.cuda.empty_cache()
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
