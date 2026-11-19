"""Token cache for the level-2 defender (feint_def.generate_l2 episodes) in the feint_cr2.data format.

PYTHONPATH=VLA python -m feint_def.cr2_data_l2 --split train --part 0 --nparts 6 --episodes VLA/l2_data/episodes \
    --out VLA/cr2_data/l2def_train
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image

from alpamayo1_5.models.base_model import SPECIAL_TOKENS
from feint_cr2.action_space import N_STEPS, quantize
from feint_cr2.data import IGNORE, _tokenize, load_processor, messages
from feint_sim import rules

from .coc_l2 import build_coc_l2
from .cr2_data import assistant_text, chunk_at
from .labels import PROMPT, cfg


def coc_for_l2(meta, rows, i, R):
    r, dt = rows[i], meta["defender"]
    dist = math.hypot(r["att_est"][0] - r["state"][0], r["att_est"][1] - r["state"][1])
    return build_coc_l2(r["mode"], r["belief"], dt["tau"], dist, R.r_engage, dt["law"], float(dt["depth"]), r["l2"])


def encode_example_l2(processor, ep_dir, meta, rows, i, R):
    r = rows[i]
    image_path = (Path(ep_dir) / r["image"]).resolve()   # absolute: CachedDataset joins it to DATASET_ROOT
    image = Image.open(image_path).convert("RGB")
    chunk = chunk_at(rows, i)
    coc = coc_for_l2(meta, rows, i, R)
    full = _tokenize(processor, messages(image, PROMPT, r["state"], assistant_text(coc, chunk)), image, False)
    prompt = _tokenize(processor, messages(image, PROMPT, r["state"]), image, True)
    ids = full["input_ids"][0]
    labels = ids.clone()
    labels[:prompt["input_ids"].shape[1]] = IGNORE
    return {"input_ids": ids, "labels": labels, "image": str(image_path),
            "action_chunk": torch.tensor(chunk, dtype=torch.float32),
            "meta": {"role": "defender_l2", "split": meta["split"], "episode_id": Path(ep_dir).name, "t": r["t"],
                     "mode": r["mode"], "belief": r["belief"], "l2": r["l2"], "coc": coc, "outcome": meta["outcome"],
                     "defender": meta["defender"]}}


def build_cache(split, episodes_root, out_dir, part=0, nparts=1, shard_size=2000, max_episodes=None):
    processor, _ = load_processor()
    R = rules.RuleConsts(cfg())
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    eps = sorted((Path(episodes_root) / split).glob("ep*"))[part::nparts]
    if max_episodes:
        eps = eps[:max_episodes]
    shard, n_shard, n_step = [], 0, 0

    def flush():
        nonlocal shard, n_shard
        if shard:
            torch.save(shard, out_dir / f"shard_p{part}_{n_shard:04d}.pt"); n_shard += 1; shard = []

    for k, ep in enumerate(eps):
        meta = json.load(open(ep / "meta.json")); meta["split"] = split
        rows = [json.loads(l) for l in open(ep / "states.jsonl")]
        for i in range(len(rows)):
            shard.append(encode_example_l2(processor, ep, meta, rows, i, R)); n_step += 1
            if len(shard) >= shard_size:
                flush()
        if (k + 1) % 100 == 0:
            print(f"{split} part {part}/{nparts}: {k+1} episodes, {n_step} steps", flush=True)
    flush()
    info = {"split": split, "part": part, "nparts": nparts, "episodes": len(eps), "steps": n_step, "shards": n_shard, "prompt": PROMPT, "role": "defender_l2"}
    json.dump(info, open(out_dir / f"index_p{part}.json", "w"))
    print(json.dumps(info), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--episodes", default="VLA/l2_data/episodes")
    ap.add_argument("--out", default=None)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--max-episodes", type=int, default=None)
    a = ap.parse_args(argv)
    build_cache(a.split, a.episodes, a.out or f"VLA/cr2_data/l2def_{a.split}", a.part, a.nparts, max_episodes=a.max_episodes)


if __name__ == "__main__":
    main()
