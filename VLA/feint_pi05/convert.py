"""feint-sim VLA release -> LeRobotDataset.

python -m feint_pi05.convert --split train --filter credited [--repo-id feint/pi05_train_credited] [--max-episodes N]
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .paths import DATASET_ROOT, LEROBOT_DATA_ROOT

FPS = 10
IMAGE_KEY = "observation.images.top"
FEATURES = {
    IMAGE_KEY: {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (5,), "names": ["x", "y", "theta", "v", "omega"]},
    "action": {"dtype": "float32", "shape": (2,), "names": ["cx", "cy"]},
}
FILTERS = {
    "all": lambda e: True,
    "feint": lambda e: not e["honest_control"],
    "credited": lambda e: bool(e["credit"]),
    "credited_lag0": lambda e: bool(e["credit"]) and e["attacker_lag"] == 0,
}
META_KEYS = ["outcome", "credit", "cf_outcome", "honest_control", "sequence", "attacker_lag", "lag_bucket",
             "length", "defender"]


def iter_episodes(split, dataset_root=DATASET_ROOT):
    """Yield (episode_id, [samples in file order]) from samples/<split>.jsonl.gz."""
    cur_id, cur = None, []
    with gzip.open(dataset_root / "samples" / f"{split}.jsonl.gz", "rt") as f:
        for line in f:
            s = json.loads(line)
            if s["episode_id"] != cur_id:
                if cur:
                    yield cur_id, cur
                cur_id, cur = s["episode_id"], []
            cur.append(s)
    if cur:
        yield cur_id, cur


def convert(split, filter, repo_id=None, root=LEROBOT_DATA_ROOT, dataset_root=DATASET_ROOT,
            max_episodes=None, overwrite=False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset   # slow import, keep local

    keep = FILTERS[filter]
    repo_id = repo_id or f"feint/pi05_{split}_{filter}"
    out_root = Path(root) / repo_id
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"{out_root} exists; pass overwrite=True / --overwrite")
        shutil.rmtree(out_root)
    out_root.parent.mkdir(parents=True, exist_ok=True)
    ds = LeRobotDataset.create(repo_id, FPS, FEATURES, root=out_root, use_videos=True, image_writer_threads=4)
    n_ep = n_step = 0
    with open(out_root / "episodes_meta.jsonl", "w") as mf:
        for ep_id, samples in iter_episodes(split, dataset_root):
            ep = samples[0]["episode"]
            if not keep(ep):
                continue
            if max_episodes is not None and n_ep >= max_episodes:
                break
            for s in sorted(samples, key=lambda s: s["t"]):
                img = np.asarray(Image.open(dataset_root / s["image"]).convert("RGB"), dtype=np.uint8)
                ds.add_frame({
                    IMAGE_KEY: img,
                    "observation.state": np.asarray(s["state"], dtype=np.float32),
                    "action": np.asarray(s["action"], dtype=np.float32),
                    "task": s["instruction"],
                })
                n_step += 1
            ds.save_episode()
            mf.write(json.dumps({"episode_index": n_ep, "episode_id": ep_id, "split": split,
                                 **{k: ep[k] for k in META_KEYS}}) + "\n")
            n_ep += 1
    ds.finalize()
    return {"episodes": n_ep, "steps": n_step, "root": str(out_root)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--filter", default="credited", choices=sorted(FILTERS))
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--root", default=str(LEROBOT_DATA_ROOT))
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    res = convert(a.split, a.filter, a.repo_id, Path(a.root), max_episodes=a.max_episodes, overwrite=a.overwrite)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
