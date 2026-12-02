"""Phase 0, tasks 1, 2 and 4: how each SFT checkpoint is loaded and prompted, what it writes, how the action is
tokenised. Writes raw generations of 20 validation samples per role, the SFT output-length distribution, the value
set of every field in the SFT targets, and a malformed-rate estimate on the token path.

python -m selfplay.audit.output_format
"""
from __future__ import annotations

import json
from collections import Counter

from .common import ROLES, pct, setup, val_examples


def main(argv=None):
    args, cfg, paths, run, say = setup("phase0-output-format", need_mib=12000, argv=argv, extra={
        "--n-malformed": dict(type=int, default=256), "--sft-sample": dict(type=int, default=20000)})
    import torch
    from feint_cr2 import data as D
    from feint_cr2.model import FeintVLA
    from .. import grammar as G
    from .. import vla

    T = cfg["rollout"]["rollout_temperature"]
    summary = {}
    for role in ROLES:
        ckpt = paths[f"{role}_sft_ckpt"]
        vlm, proc, tok, info = vla.load_vlm(ckpt, attn=cfg["model"]["attn"])
        parts = Counter()
        for n, p in vlm.named_parameters():
            parts["vision" if ".visual." in f".{n}" else "language"] += p.numel()
        s = {"checkpoint": str(ckpt), "vlm_class": type(vlm).__name__, "params": dict(parts), **info}

        # SFT targets: output length, sequence length, grammar coverage, value sets.
        train = D.CachedDataset(paths[f"sft_data_{role}"])
        items = train.items[:: max(1, len(train) // args.sft_sample)]
        out_len, seq_len, bad, values = [], [], [], {k: Counter() for k in G.FIELDS[role]}
        for e in items:
            n0 = int((e["labels"] != D.IGNORE).nonzero()[0])
            seq_len.append(len(e["input_ids"]))
            text = tok.decode(e["input_ids"][n0:], skip_special_tokens=False)
            body = text[: text.index(G.TRAJ_END) + len(G.TRAJ_END)] if G.TRAJ_END in text else text
            out_len.append(len(tok(body, add_special_tokens=False)["input_ids"]))
            p = G.parse(role, body)
            if p["malformed"]:
                bad.append(text)
                continue
            for k, v in p["fields"].items():
                if k not in ("because", "conf", "dist"):
                    values[k][str(v)] += 1
        s["sft"] = {"examples_total": len(train), "examples_read": len(items), "prompt_tokens": n0,
                    "output_tokens": {"min": min(out_len), "p50": pct(out_len, 50), "p99": pct(out_len, 99),
                                      "max": max(out_len)},
                    "sequence_tokens": {"p50": pct(seq_len, 50), "p99": pct(seq_len, 99), "max": max(seq_len)},
                    "grammar_misses": len(bad), "grammar_miss_examples": bad[:5],
                    "values": {k: dict(v.most_common()) for k, v in values.items()}}
        max_new = pct(out_len, 99) + 16
        s["max_new_tokens"] = max_new
        say(role, "SFT output tokens", s["sft"]["output_tokens"], "-> MAX_NEW_TOKENS", max_new,
            "| grammar misses", len(bad), "of", len(items))

        # 20 validation samples: raw text, token ids, log-probabilities; greedy and at the rollout temperature.
        val = D.CachedDataset(paths[f"sft_val_{role}"], proc)
        ex = val_examples(val, 20)
        batch = vla.batch_from_cache(ex, tok.pad_token_id, "cuda", torch.bfloat16)
        with open(run / f"samples_{role}.jsonl", "w") as f:
            for temp in (0.0, T):
                res = vla.generate(vlm, batch, info, temp, max_new, seed=args.seed, check=True)
                dec = vla.decode(tok, res, role)
                for i, (e, d) in enumerate(zip(ex, dec)):
                    n0 = int((e["labels"] != D.IGNORE).nonzero()[0])
                    n = int(res["length"][i])
                    f.write(json.dumps({
                        "role": role, "temperature": temp, "episode": e["meta"]["episode_id"], "t": e["meta"]["t"],
                        "prompt": tok.decode(e["input_ids"][:n0]).replace("<|image_pad|>", ""),
                        "prompt_tokens": n0, "image_tokens": int((e["input_ids"] == tok.convert_tokens_to_ids("<|image_pad|>")).sum()),
                        "generated_text": d["text"], "generated_ids": res["ids"][i, :n].tolist(),
                        "logp": [round(v, 5) for v in res["logp"][i, :n].tolist()],
                        "sft_target": tok.decode(e["input_ids"][n0:]), "malformed": d["parse"]["malformed"],
                        "reason": d["parse"]["reason"], "fields": d["parse"]["fields"],
                        "action_ids": d["parse"]["action_ids"]}) + "\n")
                s[f"samples_T{temp}"] = {"malformed": sum(d["parse"]["malformed"] for d in dec), "n": len(dec),
                                         "processor_gap": res["max_processor_gap"], "masked_logits": res["masked_logits"],
                                         "recorder_gap": res["max_recorder_gap"]}
                say(role, f"20 samples at T={temp}:", s[f"samples_T{temp}"])

        # Malformed-rate estimate on the token path (the phase-1 gate is 2 %).
        ex = val_examples(val, args.n_malformed)
        s["malformed"] = {}
        for temp in (0.0, T):
            reasons, lens = Counter(), []
            for k in range(0, len(ex), 64):
                b = vla.batch_from_cache(ex[k:k + 64], tok.pad_token_id, "cuda", torch.bfloat16)
                res = vla.generate(vlm, b, info, temp, max_new, seed=args.seed + k)
                for d, n in zip(vla.decode(tok, res, role), res["length"]):
                    reasons[d["parse"]["reason"] or "ok"] += 1
                    lens.append(int(n))
            s["malformed"][f"T{temp}"] = {"n": len(ex), "rate": 1 - reasons["ok"] / len(ex), "reasons": dict(reasons),
                                           "generated_tokens_mean": sum(lens) / len(lens), "generated_tokens_max": max(lens)}
            say(role, f"malformed at T={temp}:", s["malformed"][f"T{temp}"])

        # Is the VLM inside the stage-2 (expert) checkpoint the same weights as the stage-1 VLM?
        other = FeintVLA.from_pretrained(str(paths[f"{role}_expert_ckpt"]), attn_implementation=cfg["model"]["attn"])
        sd = other.vlm.state_dict()
        diff = max(float((p.detach().float().cpu() - sd[n].float()).abs().max()) for n, p in vlm.named_parameters())
        s["expert"] = {"checkpoint": str(paths[f"{role}_expert_ckpt"]), "vlm_max_abs_diff_vs_stage1": diff,
                       "expert_params": sum(p.numel() for m in (other.expert, other.action_in_proj, other.action_out_proj)
                                            for p in m.parameters()),
                       "stored_dtype": str(next(iter(sd.values())).dtype)}
        say(role, "expert checkpoint:", s["expert"])
        summary[role] = s
        del vlm, other
        torch.cuda.empty_cache()
    json.dump(summary, open(run / "summary.json", "w"), indent=1)
    say("wrote", run / "summary.json")


if __name__ == "__main__":
    main()
