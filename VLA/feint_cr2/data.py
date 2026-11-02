"""Dataset step -> chat example with CoC reasoning and discrete action tokens; cache; collate.

python -m feint_cr2.data build-cache --split train --filter credited
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

from alpamayo1_5.models.base_model import SPECIAL_TOKENS
from feint_pi05.convert import FILTERS, iter_episodes
from .action_space import NUM_BINS, quantize
from .coc import build_coc, decision_side
from .paths import BACKBONE, CACHE_ROOT, DATASET_ROOT

IGNORE = -100
PIXELS = 256 * 256


def load_processor(backbone=BACKBONE):
    processor = AutoProcessor.from_pretrained(str(backbone), min_pixels=PIXELS, max_pixels=PIXELS)
    tok = processor.tokenizer
    tok.add_tokens([f"<i{v}>" for v in range(NUM_BINS)])
    tok.add_tokens(list(SPECIAL_TOKENS.values()), special_tokens=True)
    tok.padding_side = "left"
    return processor, tok


def user_text(instruction, state):
    x, y, th, v, om = state
    return f"{instruction}\nState: x={x:.3f} y={y:.3f} theta={th:.2f} v={v:.2f} omega={om:.2f}"


def assistant_text(sample, intent=None):
    toks = "".join(f"<i{k}>" for k in quantize(sample["action_chunk"]))
    return (f"{SPECIAL_TOKENS['cot_start']}{build_coc(sample, intent)}{SPECIAL_TOKENS['cot_end']}"
            f"{SPECIAL_TOKENS['traj_future_start']}{toks}{SPECIAL_TOKENS['traj_future_end']}")


def messages(image, instruction, state, assistant=None):
    m = [{"role": "user", "content": [{"type": "image", "image": image},
                                      {"type": "text", "text": user_text(instruction, state)}]}]
    if assistant is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": assistant}]})
    return m


def _tokenize(processor, msgs, image, add_generation_prompt):
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
    return processor(text=[text], images=[image], return_tensors="pt")


def load_intents(split, episode_id, dataset_root=DATASET_ROOT):
    """t -> intent record of the full step log (the samples file does not carry intent.params)."""
    out = {}
    with open(Path(dataset_root) / "episodes" / split / episode_id / "states.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["t"]] = r["intent"]
    return out


def encode_example(processor, tokenizer, sample, dataset_root=DATASET_ROOT, intent=None):
    if intent is None:
        intent = load_intents(sample["split"], sample["episode_id"], dataset_root).get(sample["t"])
    image = Image.open(Path(dataset_root) / sample["image"]).convert("RGB")
    full = _tokenize(processor, messages(image, sample["instruction"], sample["state"], assistant_text(sample, intent)), image, False)
    prompt = _tokenize(processor, messages(image, sample["instruction"], sample["state"]), image, True)
    ids = full["input_ids"][0]
    n_prompt = prompt["input_ids"].shape[1]
    labels = ids.clone()
    labels[:n_prompt] = IGNORE
    return {"input_ids": ids, "labels": labels, "image": sample["image"],
            "action_chunk": torch.tensor(sample["action_chunk"], dtype=torch.float32),
            "meta": {"split": sample["split"], "episode_id": sample["episode_id"], "t": sample["t"],
                     "mode": sample["mode"], "side": decision_side(sample, intent), "tom": sample["tom"],
                     "intent_params": (intent or {}).get("params"),
                     "oracle": sample["oracle"], "sequence": sample["episode"]["sequence"],
                     "reasoning": sample["reasoning"]}}


def build_cache(split, filter, out_dir, max_episodes=None, shard_size=2000, processor_and_tokenizer=None,
                dataset_root=DATASET_ROOT):
    processor, tok = processor_and_tokenizer or load_processor()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep, shard, n_ep, n_step, n_shard = FILTERS[filter], [], 0, 0, 0

    def flush():
        nonlocal shard, n_shard
        if shard:
            torch.save(shard, out_dir / f"shard_{n_shard:04d}.pt")
            n_shard += 1
            shard = []

    for ep_id, samples in iter_episodes(split, dataset_root):
        if not keep(samples[0]["episode"]):
            continue
        if max_episodes is not None and n_ep >= max_episodes:
            break
        intents = load_intents(split, ep_id, dataset_root)
        for s in sorted(samples, key=lambda s: s["t"]):
            shard.append(encode_example(processor, tok, s, dataset_root, intent=intents.get(s["t"])))
            n_step += 1
            if len(shard) >= shard_size:
                flush()
        n_ep += 1
        if n_ep % 100 == 0:
            print(f"{split}/{filter}: {n_ep} episodes, {n_step} steps", flush=True)
    flush()
    info = {"split": split, "filter": filter, "episodes": n_ep, "steps": n_step, "shards": n_shard,
            "backbone": str(BACKBONE)}
    json.dump(info, open(out_dir / "index.json", "w"))
    return info


def add_pixels(example, processor, dataset_root=DATASET_ROOT):
    """Image tensors are not cached (1.5 MB each); the processor takes 0.5 ms per 256x256 image."""
    image = Image.open(Path(dataset_root) / example["image"]).convert("RGB")
    out = processor.image_processor(images=[image], return_tensors="pt")
    return {**example, "pixel_values": out["pixel_values"], "image_grid_thw": out["image_grid_thw"][0]}


class CachedDataset(torch.utils.data.Dataset):
    """Cached token examples; pixel values are computed on access (needs the processor)."""

    def __init__(self, root, processor=None, dataset_root=DATASET_ROOT):
        self.items = []
        for p in sorted(Path(root).glob("shard_*.pt")):
            self.items.extend(torch.load(p))
        self.processor, self.dataset_root = processor, dataset_root

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e = self.items[i]
        return add_pixels(e, self.processor, self.dataset_root) if self.processor is not None else e


def collate(examples, pad_id):
    L = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), L), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), L), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(examples), L), dtype=torch.long)
    for i, e in enumerate(examples):                      # left padding
        n = len(e["input_ids"])
        ids[i, L - n:] = e["input_ids"]
        labels[i, L - n:] = e["labels"]
        mask[i, L - n:] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask,
            "pixel_values": torch.cat([e["pixel_values"] for e in examples], 0),
            "image_grid_thw": torch.stack([e["image_grid_thw"] for e in examples], 0),
            "action_chunk": torch.stack([e["action_chunk"] for e in examples], 0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-cache")
    b.add_argument("--split", default="train")
    b.add_argument("--filter", default="credited", choices=sorted(FILTERS))
    b.add_argument("--max-episodes", type=int, default=None)
    b.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else CACHE_ROOT / f"{a.split}_{a.filter}"
    print(json.dumps(build_cache(a.split, a.filter, out, a.max_episodes)))


if __name__ == "__main__":
    main()
