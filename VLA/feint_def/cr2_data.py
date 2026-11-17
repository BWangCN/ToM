"""Defender-side chat examples for the Cosmos-Reason2 track (same cache format as feint_cr2.data, so
feint_cr2.train / CachedDataset / collate work unchanged).

user      = image + PROMPT + "State: x y theta v omega"   (defender state; no goal information)
assistant = <cot_start>{defender CoC}<cot_end><traj_future_start>{16 action tokens}<traj_future_end>
action_chunk = 8 clean defender commands from t on, last one repeated past the episode end (as the attacker set does)

python -m feint_def.cr2_data build-cache --split train --filter all [--part 0 --nparts 4]   # -> VLA/cr2_data/def_train_all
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
from feint_cr2.paths import CACHE_ROOT
from feint_pi05.convert import iter_episodes
from feint_pi05.paths import DATASET_ROOT
from feint_sim import rules
from .coc import build_coc
from .convert import FILTERS
from .labels import PROMPT, cfg, defender_steps


def chunk_at(rows, i):
    acts = [r["action"] for r in rows[i:i + N_STEPS]]
    return acts + [acts[-1]] * (N_STEPS - len(acts))


def coc_for(meta, rows, i, R):
    r, dt = rows[i], meta["defender"]
    dist = math.hypot(r["att_est"][0] - r["state"][0], r["att_est"][1] - r["state"][1])
    return build_coc(r["mode"], r["belief"], dt["tau"], dist, R.r_engage, dt["law"], float(dt["depth"]))


def assistant_text(coc, chunk):
    toks = "".join(f"<i{k}>" for k in quantize(chunk))
    return (f"{SPECIAL_TOKENS['cot_start']}{coc}{SPECIAL_TOKENS['cot_end']}"
            f"{SPECIAL_TOKENS['traj_future_start']}{toks}{SPECIAL_TOKENS['traj_future_end']}")


def encode_example(processor, image_path, meta, rows, i, R, dataset_root=DATASET_ROOT):
    r = rows[i]
    image = Image.open(Path(dataset_root) / image_path).convert("RGB")
    chunk = chunk_at(rows, i)
    coc = coc_for(meta, rows, i, R)
    full = _tokenize(processor, messages(image, PROMPT, r["state"], assistant_text(coc, chunk)), image, False)
    prompt = _tokenize(processor, messages(image, PROMPT, r["state"]), image, True)
    ids = full["input_ids"][0]
    labels = ids.clone()
    labels[:prompt["input_ids"].shape[1]] = IGNORE
    return {"input_ids": ids, "labels": labels, "image": image_path,
            "action_chunk": torch.tensor(chunk, dtype=torch.float32),
            "meta": {"role": "defender", "split": meta["split"], "episode_id": meta["episode_id"], "t": r["t"],
                     "mode": r["mode"], "belief": r["belief"], "coc": coc, "outcome": meta["outcome"],
                     "defender": meta["defender"]}}


def build_cache(split, filter, out_dir, max_episodes=None, shard_size=2000, part=0, nparts=1,
                dataset_root=DATASET_ROOT):
    processor, _ = load_processor()
    R = rules.RuleConsts(cfg())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep, shard, n_ep, n_seen, n_step, n_shard = FILTERS[filter], [], 0, 0, 0, 0

    def flush():
        nonlocal shard, n_shard
        if shard:
            torch.save(shard, out_dir / f"shard_p{part}_{n_shard:04d}.pt")
            n_shard += 1
            shard = []

    for ep_id, samples in iter_episodes(split, dataset_root):
        if not keep(samples[0]["episode"]):
            continue
        n_seen += 1
        if (n_seen - 1) % nparts != part:
            continue
        if max_episodes is not None and n_ep >= max_episodes:
            break
        meta, rows = defender_steps(Path(dataset_root) / "episodes" / split / ep_id)
        meta = dict(meta, split=split, episode_id=ep_id)
        by_t = {r["t"]: k for k, r in enumerate(rows)}
        for s in sorted(samples, key=lambda s: s["t"]):
            shard.append(encode_example(processor, s["image"], meta, rows, by_t[s["t"]], R, dataset_root))
            n_step += 1
            if len(shard) >= shard_size:
                flush()
        n_ep += 1
        if n_ep % 100 == 0:
            print(f"{split}/{filter} part {part}/{nparts}: {n_ep} episodes, {n_step} steps", flush=True)
    flush()
    info = {"split": split, "filter": filter, "part": part, "nparts": nparts, "episodes": n_ep, "steps": n_step,
            "shards": n_shard, "prompt": PROMPT}
    json.dump(info, open(out_dir / f"index_p{part}.json", "w"))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-cache")
    b.add_argument("--split", default="train")
    b.add_argument("--filter", default="all", choices=sorted(FILTERS))
    b.add_argument("--max-episodes", type=int, default=None)
    b.add_argument("--part", type=int, default=0)
    b.add_argument("--nparts", type=int, default=1)
    b.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else CACHE_ROOT / f"def_{a.split}_{a.filter}"
    print(json.dumps(build_cache(a.split, a.filter, out, a.max_episodes, part=a.part, nparts=a.nparts)))


if __name__ == "__main__":
    main()
