"""Phase 0, task 7: batched generation time per decision step on the token path (reasoning + 16 action tokens),
at batch sizes 1, 8, 32 and upward until the GPU's free memory runs out.

python -m selfplay.audit.throughput
"""
from __future__ import annotations

import json
import time

from .common import ROLES, setup


def main(argv=None):
    args, cfg, paths, run, say = setup("phase0-throughput", need_mib=20000, argv=argv, extra={
        "--batch-sizes": dict(type=int, nargs="*", default=[1, 8, 32, 64, 128, 256, 512]),
        "--reps": dict(type=int, default=3), "--max-new": dict(type=int, default=None)})
    import torch
    from feint_cr2 import data as D
    from .. import vla
    T = cfg["rollout"]["rollout_temperature"]
    out = {"temperature": T, "max_new_tokens": cfg["model"]["max_new_tokens"], "shared_gpu": True, "roles": {}}
    for role in ROLES:
        max_new = args.max_new or cfg["model"]["max_new_tokens"][role]
        vlm, proc, tok, info = vla.load_vlm(paths[f"{role}_sft_ckpt"], attn=cfg["model"]["attn"])
        val = D.CachedDataset(paths[f"sft_val_{role}"], proc)
        rows = []
        for B in args.batch_sizes:
            step = max(1, len(val) // B)
            ex = [val[(i * step) % len(val)] for i in range(B)]
            try:
                torch.cuda.reset_peak_memory_stats()
                times, toks, lens = [], [], []
                for r in range(args.reps + 1):                    # the first repetition is a warm-up
                    t0 = time.time()
                    batch = vla.batch_from_cache(ex, tok.pad_token_id, "cuda", torch.bfloat16)
                    res = vla.generate(vlm, batch, info, T, max_new, seed=args.seed + r)
                    torch.cuda.synchronize()
                    if r:
                        times.append(time.time() - t0)
                        toks.append(int(res["length"].sum()))
                        lens.append(int(res["ids"].shape[1]))
                row = {"batch": B, "seconds_per_step": sum(times) / len(times), "seconds_min": min(times),
                       "tokens_per_second": sum(toks) / sum(times), "tokens_per_sequence": sum(toks) / len(toks) / B,
                       "longest_sequence_tokens": max(lens), "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
            except torch.OutOfMemoryError:
                row = {"batch": B, "oom": True}
                torch.cuda.empty_cache()
            rows.append(row)
            say(role, json.dumps(row))
            if row.get("oom"):
                break
        out["roles"][role] = rows
        del vlm
        torch.cuda.empty_cache()
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
