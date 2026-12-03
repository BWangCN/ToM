"""Diagnosis, part 1: on SFT validation examples, how far each action path is from the SFT target, by position in
the chunk, for both roles; and the two paths against each other on the same observation and the same reasoning text.

Per example, five predicted chunks:
  tok_T   token path after the SFT target text          exp_T   expert after the SFT target text (k samples)
  tok_G   token path after its own greedy text          exp_G   expert after that same greedy text (k samples)
  exp_own expert path as it runs: its own sampled text (temperature 0.6, top-p 0.98)
tok_G is the token path as it runs at temperature 0.

python -m selfplay.diagnose.offline --role defender --n 1500
"""
from __future__ import annotations

import json

import numpy as np

from ..audit.common import setup, val_examples


def main(argv=None):
    args, cfg, paths, run, say = setup("diagnose-offline", need_mib=15000, argv=argv, extra={
        "--role": dict(required=True, choices=("attacker", "defender")), "--n": dict(type=int, default=1500),
        "--batch": dict(type=int, default=48), "--k": dict(type=int, default=4)})
    import torch
    from feint_cr2 import data as D
    from .. import vla
    from .paths import TwoPaths
    torch.manual_seed(args.seed)
    tp = TwoPaths(args.role, paths, cfg)
    ds = D.CachedDataset(paths[f"sft_val_{args.role}"], tp.proc)
    idx = list(range(0, len(ds), max(1, len(ds) // args.n)))[: args.n]
    cot_end, i0 = tp.info["ids"]["cot_end"], tp.info["i0"]
    rows, arr = [], {k: [] for k in ("target", "target_tok", "tok_T", "tokens_T", "exp_T", "tok_G", "exp_G", "exp_own")}
    for s in range(0, len(idx), args.batch):
        ex = [ds[i] for i in idx[s:s + args.batch]]
        B = len(ex)
        prompt = vla.batch_from_cache(ex, tp.pad, tp.vlm.device, tp.vlm.dtype)
        items = tp.split(prompt)
        tails_T, tgt_tok = [], []
        for e in ex:
            n = int((e["labels"] != D.IGNORE).nonzero()[0])
            out = e["input_ids"][n:]
            tails_T.append(out[: int((out == cot_end).nonzero()[0]) + 1].to(tp.vlm.device))
            tgt_tok.append([int(v) - i0 for v in out if i0 <= int(v) < i0 + 256])
        pre_T = tp.join(items, tails_T)
        tok_T, tokens_T, p_start = tp.token_chunk(pre_T)
        exp_T = tp.expert_chunk(pre_T, args.k)
        full = tp.token_full(prompt)
        ok = [f["cot_len"] is not None for f in full]
        tok_G = np.full((B, 8, 2), np.nan)
        exp_G = np.full((B, args.k, 8, 2), np.nan)
        for b, f in enumerate(full):
            if not f["parse"]["malformed"]:
                tok_G[b] = np.asarray(f["parse"]["chunk"])
        if any(ok):
            sel = [b for b in range(B) if ok[b]]
            pre_G = tp.join([items[b] for b in sel], [full[b]["ids"][: full[b]["cot_len"]].to(tp.vlm.device) for b in sel])
            exp_G[sel] = tp.expert_chunk(pre_G, args.k)
        exp_own = tp.expert_chunk(prompt, min(2, args.k), cfg["expert"]["max_generation_length"])
        for b, e in enumerate(ex):
            m = e["meta"]
            rows.append({"episode_id": m["episode_id"], "t": m["t"], "mode": m["mode"],
                         "greedy_mode": (full[b]["parse"]["fields"] or {}).get("mode"),
                         "greedy_malformed": bool(full[b]["parse"]["malformed"]),
                         "same_text": full[b]["cot_len"] is not None and
                                      full[b]["ids"][: full[b]["cot_len"]].tolist() == tails_T[b].tolist(),
                         "p_start": float(p_start[b])})
        for k, v in (("target", np.stack([e["action_chunk"].numpy() for e in ex])), ("target_tok", np.asarray(tgt_tok)),
                     ("tok_T", tok_T), ("tokens_T", tokens_T), ("exp_T", exp_T), ("tok_G", tok_G), ("exp_G", exp_G),
                     ("exp_own", exp_own)):
            arr[k].append(v)
        say(f"{min(s + args.batch, len(idx))}/{len(idx)} examples")
    np.savez(run / "chunks.npz", **{k: np.concatenate(v) for k, v in arr.items()})
    json.dump(rows, open(run / "rows.json", "w"))
    say("peak GPU memory", round(torch.cuda.max_memory_allocated() / 2**20), "MiB")
    say("wrote", run / "chunks.npz")


if __name__ == "__main__":
    main()
