"""Two-stage training. Stage 1: VLM SFT (reasoning + action tokens). Stage 2: frozen VLM, flow-matching expert.

python -m feint_cr2.train --stage 1 --data VLA/cr2_data/train_credited --val VLA/cr2_data/val_all --out VLA/outputs/cr2_stage1_credited
python -m feint_cr2.train --stage 2 --init VLA/outputs/cr2_stage1_credited/final --data ... --out VLA/outputs/cr2_stage2_credited
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from transformers import Trainer, TrainingArguments

from . import data as D
from .model import load_model, set_trainable
from .paths import BACKBONE


class _Wrapped(torch.nn.Module):
    """Trainer calls model(**batch) and reads .loss / ["loss"]; route the stage and expose save_pretrained."""

    def __init__(self, model, stage):
        super().__init__()
        self.model, self.stage = model, stage
        self.config = model.config

    def forward(self, **batch):
        out = self.model(**batch, stage=self.stage)
        return {"loss": out["loss"], "logits": out["logits"]} if self.stage == 1 else {"loss": out["loss"]}

    def save_pretrained(self, path, **kw):
        kw.pop("state_dict", None)
        self.model.save_pretrained(path, **kw)


class _Trainer(Trainer):
    """Save through FeintVLA.save_pretrained (the wrapper is not a PreTrainedModel, and the VLM has tied weights
    that safetensors refuses to write from a raw state dict)."""

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.model.model.save_pretrained(output_dir)
        torch.save(self.args, Path(output_dir) / "training_args.bin")


def _token_metrics(i0, eval_pred):
    preds, labels = eval_pred
    preds, labels = preds[:, :-1], labels[:, 1:]              # next-token alignment
    sup = labels != D.IGNORE
    is_act = (labels >= i0) & (labels < i0 + 256)
    return {"token_acc": float((preds == labels)[sup].mean()) if sup.any() else 0.0,
            "action_token_acc": float((preds == labels)[is_act].mean()) if is_act.any() else 0.0}


def _preprocess_logits(logits, labels):
    return logits.argmax(-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=str(BACKBONE))
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--eval-examples", type=int, default=512)
    ap.add_argument("--save-only-model", action="store_true",
                    help="checkpoints without optimizer state (~5 GB instead of ~12 GB); no resume, but disk-safe")
    a = ap.parse_args(argv)
    lr = a.lr or (2e-5 if a.stage == 1 else 1e-4)

    processor, tok = D.load_processor(a.init if Path(a.init).exists() else BACKBONE)
    model = load_model(a.init, attn=a.attn, device="cuda")
    set_trainable(model, a.stage)
    if a.stage == 1:
        model.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train_ds = D.CachedDataset(a.data, processor)
    if a.max_examples:
        train_ds.items = train_ds.items[: a.max_examples]
    val_ds = None
    if a.val:
        val_ds = D.CachedDataset(a.val, processor)
        val_ds.items = val_ds.items[:: max(1, len(val_ds) // a.eval_examples)][: a.eval_examples]
    collate = partial(D.collate, pad_id=tok.pad_token_id)
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs,
        gradient_accumulation_steps=a.accum, learning_rate=lr, lr_scheduler_type="cosine", warmup_steps=100,
        num_train_epochs=a.epochs, max_steps=a.max_steps, bf16=True, logging_steps=10,
        eval_strategy="steps" if val_ds else "no", eval_steps=a.save_steps, save_steps=a.save_steps,
        save_total_limit=3, save_only_model=a.save_only_model, dataloader_num_workers=4, remove_unused_columns=False, report_to="none", seed=1000,
        label_names=["labels"], prediction_loss_only=a.stage == 2, eval_accumulation_steps=8,
    )
    i0 = tok.convert_tokens_to_ids("<i0>")
    trainer = _Trainer(model=_Wrapped(model, a.stage), args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate,
                      compute_metrics=partial(_token_metrics, i0) if a.stage == 1 else None,
                      preprocess_logits_for_metrics=_preprocess_logits if a.stage == 1 else None)
    trainer.train()
    final = Path(a.out) / "final"
    model.save_pretrained(final)
    tok.save_pretrained(final)
    processor.save_pretrained(final)
    json.dump({"stage": a.stage, "init": a.init, "data": a.data, "lr": lr, "steps": trainer.state.global_step,
               "log_history": trainer.state.log_history}, open(final / "feint_cr2_run.json", "w"), indent=1)
    print(f"saved {final}")


if __name__ == "__main__":
    main()
