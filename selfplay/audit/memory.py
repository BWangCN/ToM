"""Phase 0, task 8: dry-run of one training step that updates every VLM weight, at the longest sequence length.
Master weights in 32-bit floats, bf16 autocast in the forward pass, AdamW. The loss has the four terms of the brief
in shape (clipped policy gradient on generated tokens, cross-entropy on a second "relabelled" forward, KL to a
frozen bf16 copy, SFT replay on a quarter-size minibatch) with placeholder advantages: only memory and time are
measured. Nothing is saved.

python -m selfplay.audit.memory
"""
from __future__ import annotations

import json
import time

from .common import setup


def main(argv=None):
    args, cfg, paths, run, say = setup("phase0-memory", argv=argv, extra={
        "--role": dict(default="defender"), "--need-mib": dict(type=int, default=36000),
        "--minibatches": dict(type=int, nargs="*", default=[4, 8, 16, 32, 64])})
    from .. import gpu
    # The peak is what this run measures, so the margin rule cannot be applied yet: take the freest GPU that holds
    # the estimate (weights + gradients + two Adam moments in fp32 = 4 x 8.5 GB) and report what happened.
    gpu.pick(args.need_mib, 0.0, cfg["machine"]["gpus"], log=say)
    import torch
    import torch.nn.functional as F
    from feint_cr2 import data as D
    from .. import vla
    role, tc = args.role, cfg["train"]
    vlm, proc, tok, info = vla.load_vlm(paths[f"{role}_sft_ckpt"], dtype=torch.float32, attn=cfg["model"]["attn"])
    ref, *_ = vla.load_vlm(paths[f"{role}_sft_ckpt"], dtype=torch.bfloat16, attn=cfg["model"]["attn"])
    for p in ref.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in vlm.parameters())
    assert all(p.dtype == torch.float32 and p.requires_grad for p in vlm.parameters())
    opt = torch.optim.AdamW(vlm.parameters(), lr=tc["lr"], weight_decay=0.0)
    ds = D.CachedDataset(paths[f"sft_data_{role}"], proc)
    longest = sorted(range(len(ds.items)), key=lambda i: -len(ds.items[i]["input_ids"]))[:64]
    L = len(ds.items[longest[0]]["input_ids"])
    probe = max(vlm.parameters(), key=lambda p: p.numel())
    out = {"role": role, "params": n_params, "sequence_tokens": L, "lr": tc["lr"], "shared_gpu": True,
           "after_load_gib": torch.cuda.memory_allocated() / 2**30, "steps": []}
    say("loaded fp32 learner + bf16 reference:", round(out["after_load_gib"], 1), "GiB; longest sequence", L, "tokens")

    def batch(n, offset=0):
        b = D.collate([ds[longest[(offset + i) % len(longest)]] for i in range(n)], tok.pad_token_id)
        return {k: v.cuda() for k, v in b.items() if k != "action_chunk"}

    def forward(model, b):
        """Logits at the generated positions only: [N, vocabulary]."""
        h = model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], pixel_values=b["pixel_values"],
                        image_grid_thw=b["image_grid_thw"]).last_hidden_state
        gen = b["labels"] != D.IGNORE
        gen[:, 1:], gen[:, 0] = gen[:, 1:].clone(), False          # logits at position k-1 predict token k
        pos = torch.roll(gen, -1, 1)
        return model.lm_head(h[pos]).float(), b["input_ids"][gen]

    for ckpt in (False, True):
        if ckpt:
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for mb in args.minibatches:
            row = {"minibatch": mb, "sft_minibatch": max(1, int(mb * tc["sft_minibatch_frac"])), "gradient_checkpointing": ckpt}
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                before = probe.detach().clone()
                t0 = time.time()
                opt.zero_grad(set_to_none=True)
                b = batch(mb)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, tokens = forward(vlm, b)
                    logp = torch.log_softmax(logits, -1)
                    lp = logp.gather(-1, tokens[:, None])[:, 0]
                    ratio = torch.exp(lp - lp.detach())
                    adv = torch.where(torch.rand_like(lp) < 0.5, 1.0, -1.0)
                    l_choice = -torch.minimum(ratio * adv, ratio.clamp(1 - tc["clip_eps"], 1 + tc["clip_eps"]) * adv).mean()
                    with torch.no_grad():
                        ref_logp = torch.log_softmax(forward(ref, {**b, "pixel_values": b["pixel_values"].to(ref.dtype)})[0], -1)
                    l_kl = (logp.exp() * (logp - ref_logp)).sum(-1).mean()
                    loss = l_choice + tc["kl_weight"] * l_kl
                    loss.backward()
                    del logits, logp, ref_logp, loss
                    b2 = batch(mb, offset=mb)                          # the relabelled sequences: a second forward
                    logits, tokens = forward(vlm, b2)
                    l_belief = F.cross_entropy(logits, tokens)
                    (tc["belief_weight"] * l_belief).backward()
                    del logits
                    b3 = batch(row["sft_minibatch"], offset=2 * mb)    # SFT replay
                    logits, tokens = forward(vlm, b3)
                    l_sft = F.cross_entropy(logits, tokens)
                    (tc["sft_weight"] * l_sft).backward()
                    del logits
                gn = float(torch.nn.utils.clip_grad_norm_(vlm.parameters(), tc["grad_clip"]))
                opt.step()
                torch.cuda.synchronize()
                after = probe.detach()
                row.update(seconds=time.time() - t0, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                           peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, grad_norm=gn,
                           l_choice=float(l_choice.detach()), l_kl=float(l_kl.detach()), l_belief=float(l_belief.detach()), l_sft=float(l_sft.detach()),
                           probe_changed_fp32=float((after != before).float().mean()),
                           probe_changed_if_bf16=float((after.bfloat16() != before.bfloat16()).float().mean()))
            except torch.OutOfMemoryError as e:
                row.update(oom=True, message=str(e)[:200])
                opt.zero_grad(set_to_none=True)
            out["steps"].append(row)
            say(json.dumps(row))
            if row.get("oom"):
                break
    json.dump(out, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
