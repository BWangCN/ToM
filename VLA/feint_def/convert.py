"""feint-sim VLA release -> LeRobotDataset for the DEFENDER (orange robot).

Same episodes, frames, fps, chunking and feature layout as feint_pi05.convert; only the role differs:
state = defender [x, y, theta, v, omega], action = clean defender rule command (see feint_def.labels),
task = feint_def.labels.PROMPT (no goal information: the defender is never told which square is real).

python -m feint_def.convert --split train --filter all [--repo-id feint/def_train_all] [--max-episodes N]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from feint_pi05.convert import FEATURES, FPS, IMAGE_KEY, META_KEYS, iter_episodes
from feint_pi05.paths import DATASET_ROOT, LEROBOT_DATA_ROOT
from .labels import PROMPT, defender_steps

FILTERS = {
    "all": lambda e: True,                                   # the rule plays the same whether it wins or loses
    "def_win": lambda e: e["outcome"] != "win",              # episodes the defender won (capture / decoy / timeout)
    "att_win": lambda e: e["outcome"] == "win",
    "feint": lambda e: not e["honest_control"],              # attacker actually feinted
}


def convert(split, filter, repo_id=None, root=LEROBOT_DATA_ROOT, dataset_root=DATASET_ROOT,
            max_episodes=None, overwrite=False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset   # slow import, keep local

    keep = FILTERS[filter]
    repo_id = repo_id or f"feint/def_{split}_{filter}"
    out_root = Path(root) / repo_id
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"{out_root} exists; pass overwrite=True / --overwrite")
        shutil.rmtree(out_root)
    out_root.parent.mkdir(parents=True, exist_ok=True)
    ds = LeRobotDataset.create(repo_id, FPS, FEATURES, root=out_root, use_videos=True, image_writer_threads=4)
    n_ep = n_step = 0
    modes = {"GUARD": 0, "ENGAGE": 0}
    with open(out_root / "episodes_meta.jsonl", "w") as mf:
        for ep_id, samples in iter_episodes(split, dataset_root):
            ep = samples[0]["episode"]
            if not keep(ep):
                continue
            if max_episodes is not None and n_ep >= max_episodes:
                break
            _, rows = defender_steps(Path(dataset_root) / "episodes" / split / ep_id)
            by_t = {r["t"]: r for r in rows}
            for s in sorted(samples, key=lambda s: s["t"]):
                r = by_t[s["t"]]
                img = np.asarray(Image.open(dataset_root / s["image"]).convert("RGB"), dtype=np.uint8)
                ds.add_frame({
                    IMAGE_KEY: img,
                    "observation.state": np.asarray(r["state"], dtype=np.float32),
                    "action": np.asarray(r["action"], dtype=np.float32),
                    "task": PROMPT,
                })
                modes[r["mode"]] += 1
                n_step += 1
            ds.save_episode()
            mf.write(json.dumps({"episode_index": n_ep, "episode_id": ep_id, "split": split, "role": "defender",
                                 **{k: ep[k] for k in META_KEYS}}) + "\n")
            n_ep += 1
    ds.finalize()
    return {"episodes": n_ep, "steps": n_step, "modes": modes, "root": str(out_root)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--filter", default="all", choices=sorted(FILTERS))
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--root", default=str(LEROBOT_DATA_ROOT))
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    res = convert(a.split, a.filter, a.repo_id, Path(a.root), max_episodes=a.max_episodes, overwrite=a.overwrite)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
