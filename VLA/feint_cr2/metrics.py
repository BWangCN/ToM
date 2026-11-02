"""Language metrics of a checkpoint on cached val examples (greedy reasoning generation).

python -m feint_cr2.metrics --checkpoint VLA/outputs/cr2_stage1_credited/final --val VLA/cr2_data/val_all --n 1000 \
       --out VLA/outputs/cr2_stage1_credited/metrics_val.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from transformers import LogitsProcessorList, StoppingCriteriaList

from alpamayo1_5.models.alpamayo1_5 import ExpertLogitsProcessor
from alpamayo1_5.models.base_model import SPECIAL_TOKENS
from alpamayo1_5.models.token_utils import StopAfterEOS
from . import data as D
from .coc import SIDE, parse_coc
from .model import FeintVLA


@torch.no_grad()
def generate_reasoning(model, tok, batch, device, max_new=96):
    """Greedy reasoning text for a collated batch whose input_ids end at the assistant prompt."""
    eos = tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_start"])
    out = model.vlm.generate(
        input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device),
        pixel_values=batch["pixel_values"].to(device, model.vlm.dtype), image_grid_thw=batch["image_grid_thw"].to(device),
        do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
        stopping_criteria=StoppingCriteriaList([StopAfterEOS(eos_token_id=eos)]),
        logits_processor=LogitsProcessorList([ExpertLogitsProcessor(model.config.traj_token_start_idx,
                                                                    model.config.traj_vocab_size)]))
    gen = out[:, batch["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=False)
    return [t.split(SPECIAL_TOKENS["cot_start"])[-1].split(SPECIAL_TOKENS["cot_end"])[0].strip() for t in texts]


def prompt_only(example):
    """Cut a cached example back to the prompt (everything before the first supervised token)."""
    n = int((example["labels"] != D.IGNORE).nonzero()[0])
    e = dict(example)
    e["input_ids"], e["labels"] = example["input_ids"][:n], example["labels"][:n]
    return e


def score(pred_texts, examples):
    rows = []
    for text, ex in zip(pred_texts, examples):
        p, m = parse_coc(text), ex["meta"]
        tom, oracle, side_true = m["tom"], m["oracle"], m.get("side")
        belief_side = ("right" if oracle["def_belief"] > 0 else "left") if abs(oracle["def_belief"]) > 0.4 else None
        rows.append({
            "parsed": p["decision"] is not None,
            "decision": p["decision"] == m["mode"],
            "side": (p["side"] == side_true) if side_true else None,
            "committed": p["defender"]["committed"] == SIDE[tom["def_committed_side"]],
            "oracle": (p["defender"]["committed"] == belief_side) if belief_side else None,
            "deceived": p["defender"]["deceived"] == bool(tom["def_deceived"]),
            "lag_err": abs(p["defender"]["lag"] - int(tom["tau_hat"])) if p["defender"]["lag"] is not None else None,
        })

    def mean(k):
        v = [r[k] for r in rows if r[k] is not None]
        return float(np.mean(v)) if v else None

    return {"n": len(rows), "parsed_frac": mean("parsed"), "decision_acc": mean("decision"), "side_acc": mean("side"),
            "defender_committed_acc": mean("committed"), "defender_oracle_acc": mean("oracle"),
            "deceived_acc": mean("deceived"), "lag_mae": mean("lag_err")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = "cuda"
    model = FeintVLA.from_pretrained(a.checkpoint, attn_implementation=a.attn).to(device=device, dtype=torch.bfloat16).eval()
    processor, tok = D.load_processor(a.checkpoint)
    ds = D.CachedDataset(a.val, processor)
    idx = list(range(0, len(ds), max(1, len(ds) // a.n)))[: a.n]
    texts, items = [], []
    for i in range(0, len(idx), a.bs):
        batch_items = [ds[j] for j in idx[i:i + a.bs]]
        batch = D.collate([prompt_only(e) for e in batch_items], tok.pad_token_id)
        texts += generate_reasoning(model, tok, batch, device)
        items += batch_items
        if (i // a.bs) % 10 == 0:
            print(f"{len(texts)}/{len(idx)}", flush=True)
    res = score(texts, items)
    res["examples"] = [{"pred": t, "true_mode": e["meta"]["mode"], "true_side": e["meta"].get("side")}
                       for t, e in list(zip(texts, items))[:20]]
    json.dump(res, open(a.out, "w"), indent=1)
    print({k: v for k, v in res.items() if k != "examples"})


if __name__ == "__main__":
    main()
