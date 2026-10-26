# Feint-Sim pi0.5 Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the feint-sim VLA dataset to LeRobot format, fine-tune pi0.5 on it, and measure the closed-loop win rate in FeintEnv against the honest-sprint (0.089) and expert (0.311) references.

**Architecture:** A new package `VLA/feint_pi05/` holds a converter (dataset jsonl + PNGs -> LeRobotDataset), a policy adapter (LeRobot checkpoint -> `act(obs) -> [cx, cy]`), a closed-loop evaluator over `feint_sim.vla_env.FeintEnv`, and a report generator. Training itself is the stock `lerobot-train` CLI pinned in `train.sh`.

**Tech Stack:** Python 3.10 conda env `lerobot` (lerobot 0.4.4, torch 2.10 cu128, transformers 4.57), `feint_sim` 1.6.0 from the dataset's `code/` zip, pytest.

Spec: `docs/superpowers/specs/2026-10-25-feint-pi05-finetune-design.md`.

## Global Constraints

- Python for everything here: `PY=~/miniconda3/envs/lerobot/bin/python`; CLIs at `~/miniconda3/envs/lerobot/bin/`. Never use `env_isaaclab` or bare `python3`.
- Run from the repo root `/home/mkim229/ToM`.
- Do not modify any existing file outside `VLA/` and `docs/superpowers/`. Commit only files under `VLA/` and `docs/superpowers/`; never `git add data/`.
- Dataset root: `data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24` (already extracted, git-untracked).
- pi0.5 weights: `VLA/checkpoints/pi05_base_a538eb27` (revision `a538eb27` of `lerobot/pi05_base`; newer revisions carry a `relative_actions_processor` step that lerobot 0.4.4 cannot load). The checkpoints dir is git-ignored.
- LeRobot keys: `observation.images.top` (256x256x3 uint8 video), `observation.state` float32[5], `action` float32[2], `task` string. fps 10.
- Normalization MEAN_STD for ACTION and STATE, IDENTITY for VISUAL.
- `chunk_size=10`, `empty_cameras=2`, relative actions off.
- Tokenizer `google/paligemma-3b-pt-224` is gated: the user must accept its license on the Hub before Task 5 (training). Tasks 1-4 do not need it.
- Known facts about the installed LeRobot API (verified 2026-10-25):
  - `LeRobotDataset.create(repo_id, fps, features, root=None, use_videos=True, image_writer_threads=0, ...)`; `ds.add_frame(frame_dict)` where the dict holds every feature plus `"task"`; `ds.save_episode()`; `ds.finalize()` at the end.
  - Image feature spec: `{"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]}`; `add_frame` accepts HxWx3 uint8 numpy.
  - `HF_LEROBOT_HOME` defaults to `~/.cache/huggingface/lerobot`; we pass `root=` explicitly to keep datasets under `VLA/lerobot_data/<repo_id>`.
  - Policy loading for eval: `PI05Policy.from_pretrained(dir)` and `make_pre_post_processors(policy.config, dir)`; the preprocessor takes a dict with image tensors `[B,3,H,W]` float in [0,1], `observation.state` `[B,5]`, and `task` list[str]; `policy.select_action(batch)` returns `[B, action_dim]`; the postprocessor unnormalizes.

---

### Task 1: Package scaffold, paths, env script

**Files:**
- Create: `VLA/.gitignore`, `VLA/README.md`, `VLA/setup_env.sh`, `VLA/feint_pi05/__init__.py`, `VLA/feint_pi05/paths.py`, `VLA/tests/__init__.py`, `VLA/tests/test_paths.py`

**Interfaces:**
- Produces: `feint_pi05.paths.DATASET_ROOT: Path`, `LEROBOT_DATA_ROOT: Path` (`VLA/lerobot_data`), `OUTPUTS_ROOT: Path` (`VLA/outputs`), `PI05_BASE: Path`, `SIM_CODE_ZIP: Path`; each overridable by env vars `FEINT_DATASET_ROOT`, `FEINT_LEROBOT_DATA`, `FEINT_OUTPUTS`, `FEINT_PI05_BASE`.

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_paths.py`:
```python
from pathlib import Path
from feint_pi05 import paths


def test_dataset_root_exists_and_has_samples():
    assert (paths.DATASET_ROOT / "samples" / "val.jsonl.gz").is_file()


def test_roots_are_absolute():
    for p in (paths.DATASET_ROOT, paths.LEROBOT_DATA_ROOT, paths.OUTPUTS_ROOT, paths.PI05_BASE):
        assert isinstance(p, Path) and p.is_absolute()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/mkim229/ToM && PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_paths.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'feint_pi05'`

- [ ] **Step 3: Write the package files**

`VLA/feint_pi05/__init__.py`: empty.

`VLA/feint_pi05/paths.py`:
```python
"""Where things live. Every path is absolute and can be overridden with an environment variable."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VLA_ROOT = REPO_ROOT / "VLA"


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


DATASET_ROOT = _env("FEINT_DATASET_ROOT", REPO_ROOT / "data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24")
LEROBOT_DATA_ROOT = _env("FEINT_LEROBOT_DATA", VLA_ROOT / "lerobot_data")
OUTPUTS_ROOT = _env("FEINT_OUTPUTS", VLA_ROOT / "outputs")
PI05_BASE = _env("FEINT_PI05_BASE", VLA_ROOT / "checkpoints/pi05_base_a538eb27")
SIM_CODE_ZIP = DATASET_ROOT / "code/feint-sim-1.6.0-ea7ee99.zip"
```

`VLA/.gitignore`:
```
checkpoints/
lerobot_data/
outputs/
sim_code/
__pycache__/
```

`VLA/setup_env.sh` (documents what was done by hand; idempotent):
```bash
#!/usr/bin/env bash
# One-time environment setup for VLA/feint_pi05. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV=~/miniconda3/envs/lerobot
[ -x "$ENV/bin/python" ] || conda create -y -n lerobot python=3.10
$ENV/bin/pip install -q 'lerobot[transformers-dep,peft]==0.4.4' accelerate safetensors num2words pytest
# simulator from the dataset release
ZIP=data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24/code/feint-sim-1.6.0-ea7ee99.zip
mkdir -p VLA/sim_code && unzip -oq "$ZIP" -d VLA/sim_code
$ENV/bin/pip install -q -e VLA/sim_code/feint-sim-1.6.0
# pi0.5 weights at a revision lerobot 0.4.4 can load
[ -f VLA/checkpoints/pi05_base_a538eb27/model.safetensors ] || \
  $ENV/bin/hf download lerobot/pi05_base --revision a538eb27 --local-dir VLA/checkpoints/pi05_base_a538eb27
echo "done. Accept https://huggingface.co/google/paligemma-3b-pt-224 on the Hub before training."
```

`VLA/README.md`: short usage (setup, convert, train, evaluate commands) copied from the task commands below.

- [ ] **Step 4: Run the env script and the test**

Run: `bash VLA/setup_env.sh && PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_paths.py -q`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add VLA/.gitignore VLA/README.md VLA/setup_env.sh VLA/feint_pi05 VLA/tests docs/superpowers/plans/2026-10-25-feint-pi05-finetune.md
git commit -m "VLA/feint_pi05: scaffold, paths, env setup"
```

---

### Task 2: Dataset converter

**Files:**
- Create: `VLA/feint_pi05/convert.py`, `VLA/tests/test_convert.py`

**Interfaces:**
- Produces: `convert(split: str, filter: str, repo_id: str, root: Path, dataset_root: Path = DATASET_ROOT, max_episodes: int | None = None, overwrite: bool = False) -> dict` returning `{"episodes": int, "steps": int, "root": str}`; CLI `python -m feint_pi05.convert --split train --filter credited`.
- Episode selection: `FILTERS = {"all": lambda e: True, "feint": lambda e: not e["honest_control"], "credited": lambda e: e["credit"], "credited_lag0": lambda e: e["credit"] and e["attacker_lag"] == 0}` applied to the `episode` dict of each sample.
- Default repo id: `feint/pi05_{split}_{filter}`. Writes `<root>/episodes_meta.jsonl` next to the dataset.

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_convert.py`:
```python
import gzip, json
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from feint_pi05 import convert, paths


def _first_episodes(split, n):
    out, seen = {}, []
    with gzip.open(paths.DATASET_ROOT / "samples" / f"{split}.jsonl.gz", "rt") as f:
        for line in f:
            s = json.loads(line)
            if s["episode_id"] not in out:
                if len(seen) == n:
                    break
                seen.append(s["episode_id"]); out[s["episode_id"]] = []
            out[s["episode_id"]].append(s)
    return out


def test_convert_three_val_episodes(tmp_path):
    eps = _first_episodes("val", 3)
    res = convert.convert("val", "all", "test/val3", tmp_path, max_episodes=3)
    ds = LeRobotDataset("test/val3", root=tmp_path / "test/val3")
    assert res["episodes"] == 3 and ds.meta.total_episodes == 3
    assert res["steps"] == sum(len(v) for v in eps.values()) == len(ds)
    assert ds.fps == 10
    first = next(iter(eps.values()))
    item = ds[0]
    np.testing.assert_allclose(item["action"].numpy(), first[0]["action"], atol=1e-4)
    np.testing.assert_allclose(item["observation.state"].numpy(), first[0]["state"], atol=1e-4)
    assert item["task"] == first[0]["instruction"]
    img = item["observation.images.top"]            # [3, 256, 256] float in [0, 1]
    assert tuple(img.shape) == (3, 256, 256)
    rgb = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    blue = ((rgb[..., 2] > 150) & (rgb[..., 0] < 100)).sum()
    orange = ((rgb[..., 0] > 180) & (rgb[..., 2] < 100)).sum()
    assert blue > 20 and orange > 20                 # both robots survive video encoding
    meta = [json.loads(l) for l in open(tmp_path / "test/val3/episodes_meta.jsonl")]
    assert len(meta) == 3 and meta[0]["episode_id"] == list(eps)[0] and "outcome" in meta[0]


def test_filter_credited_keeps_only_credited(tmp_path):
    res = convert.convert("val", "credited", "test/val_cred", tmp_path, max_episodes=2)
    meta = [json.loads(l) for l in open(tmp_path / "test/val_cred/episodes_meta.jsonl")]
    assert res["episodes"] == 2 and all(m["credit"] for m in meta)


def test_refuses_overwrite(tmp_path):
    convert.convert("val", "all", "test/v", tmp_path, max_episodes=1)
    import pytest
    with pytest.raises(FileExistsError):
        convert.convert("val", "all", "test/v", tmp_path, max_episodes=1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_convert.py -q`
Expected: FAIL, `ImportError: cannot import name 'convert'`

- [ ] **Step 3: Write the converter**

`VLA/feint_pi05/convert.py`:
```python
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
    """Yield (episode_id, [samples in time order]) from samples/<split>.jsonl.gz (grouped, file order)."""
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
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_convert.py -q`
Expected: `3 passed`. If the blue/orange assertion fails, the video codec destroyed the thin markers: switch `use_videos=True` to `False` and the dtype to `"image"`, rerun.

- [ ] **Step 5: Convert the real splits (background, ~minutes each)**

Run:
```bash
PY=~/miniconda3/envs/lerobot/bin/python
PYTHONPATH=VLA $PY -m feint_pi05.convert --split train --filter credited
PYTHONPATH=VLA $PY -m feint_pi05.convert --split train --filter all
PYTHONPATH=VLA $PY -m feint_pi05.convert --split val --filter all
```
Expected JSON: train/credited `{"episodes": 1035, ...}`, train/all `{"episodes": 3800, "steps": 132186, ...}`, val/all `{"episodes": 360, "steps": 12614, ...}`.

- [ ] **Step 6: Commit**

```bash
git add VLA/feint_pi05/convert.py VLA/tests/test_convert.py
git commit -m "feint_pi05: dataset converter to LeRobot format"
```

---

### Task 3: Policy adapter

**Files:**
- Create: `VLA/feint_pi05/policy.py`, `VLA/tests/test_policy_adapter.py`

**Interfaces:**
- Produces: `class FeintPolicy` with `__init__(self, policy, preprocessor, postprocessor, device, n_action_steps=2)`, `reset()`, `act(obs: dict) -> np.ndarray[2]`, attribute `nan_count: int`; `load_policy(checkpoint_dir: str | Path, device="cuda", n_action_steps=2) -> FeintPolicy`; helper `to_batch(obs) -> dict` and `clip_unit(a: np.ndarray) -> np.ndarray`.
- `obs` is the FeintEnv observation: `image` HxWx3 uint8, `instruction` str, `state` list[5].

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_policy_adapter.py`:
```python
import numpy as np, torch
from feint_pi05 import policy as P


class FakePolicy:
    def __init__(self, out):
        self.out, self.calls, self._action_queue = out, [], []
    def select_action(self, batch):
        self.calls.append(batch)
        return torch.tensor([self.out], dtype=torch.float32)
    def reset(self):
        self._action_queue.clear()


def identity(x):
    return x


def _obs():
    img = np.zeros((256, 256, 3), np.uint8); img[10, 10] = (0, 0, 255)
    return {"image": img, "instruction": "go left", "state": [0.5, 0.1, 1.57, 0.0, 0.0]}


def test_to_batch_shapes_and_keys():
    b = P.to_batch(_obs())
    assert tuple(b["observation.images.top"].shape) == (1, 3, 256, 256)
    assert b["observation.images.top"].dtype == torch.float32 and float(b["observation.images.top"].max()) == 1.0
    assert tuple(b["observation.state"].shape) == (1, 5) and b["task"] == ["go left"]


def test_act_returns_two_dims_clipped():
    fp = P.FeintPolicy(FakePolicy([3.0, 4.0, 9.0]), identity, identity, device="cpu")
    a = fp.act(_obs())
    assert a.shape == (2,) and np.allclose(a, [0.6, 0.8])


def test_act_nan_becomes_zero_and_is_counted():
    fp = P.FeintPolicy(FakePolicy([float("nan"), 0.1]), identity, identity, device="cpu")
    assert np.allclose(fp.act(_obs()), [0, 0]) and fp.nan_count == 1


def test_clip_unit_keeps_inside():
    assert np.allclose(P.clip_unit(np.array([0.3, -0.4])), [0.3, -0.4])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_policy_adapter.py -q`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Write the adapter**

`VLA/feint_pi05/policy.py`:
```python
"""LeRobot pi0.5 checkpoint -> callable for feint_sim.vla_env.FeintEnv."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

IMAGE_KEY = "observation.images.top"


def to_batch(obs):
    img = torch.from_numpy(np.ascontiguousarray(obs["image"])).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    state = torch.as_tensor(np.asarray(obs["state"], dtype=np.float32)).unsqueeze(0)
    return {IMAGE_KEY: img, "observation.state": state, "task": [obs["instruction"]]}


def clip_unit(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(a))
    return a / n if n > 1.0 else a


class FeintPolicy:
    def __init__(self, policy, preprocessor, postprocessor, device="cuda", n_action_steps=2):
        self.policy, self.pre, self.post, self.device = policy, preprocessor, postprocessor, device
        if hasattr(policy, "config"):
            policy.config.n_action_steps = n_action_steps
        self.nan_count = 0

    def reset(self):
        self.policy.reset()

    @torch.no_grad()
    def act(self, obs):
        batch = self.pre(to_batch(obs))
        out = self.policy.select_action(batch)
        out = self.post(out)
        a = np.asarray(out.detach().cpu().numpy() if torch.is_tensor(out) else out, dtype=np.float64).reshape(-1)[:2]
        if not np.all(np.isfinite(a)):
            self.nan_count += 1
            a = np.zeros(2)
        return clip_unit(a)


def load_policy(checkpoint_dir, device="cuda", n_action_steps=2):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors

    d = str(Path(checkpoint_dir))
    policy = PI05Policy.from_pretrained(d).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, d,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return FeintPolicy(policy, pre, post, device=device, n_action_steps=n_action_steps)
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_policy_adapter.py -q`
Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add VLA/feint_pi05/policy.py VLA/tests/test_policy_adapter.py
git commit -m "feint_pi05: policy adapter from LeRobot checkpoint to FeintEnv actions"
```

---

### Task 4: Closed-loop evaluator and report

**Files:**
- Create: `VLA/feint_pi05/evaluate.py`, `VLA/feint_pi05/report.py`, `VLA/tests/test_evaluate.py`

**Interfaces:**
- Produces: `evaluate.run(policy_fn, split, n, start=0, label="") -> list[dict]` (one dict per episode: `index, outcome, length, defender{tau,g,rho,depth,law}, true_goal, label`), `evaluate.write_jsonl(rows, path)`; CLI `python -m feint_pi05.evaluate --checkpoint DIR|--policy honest --split test_id --n 560 --n-action-steps 2 --out FILE`.
- `report.summarize(rows) -> dict` with `win_rate`, `n`, `by_tau`, `by_rho`, `outcomes`; `report.markdown(summaries: dict[label, dict]) -> str` including the fixed reference rows `honest 0.089` and `expert 0.311` (test_id); CLI `python -m feint_pi05.report a.jsonl b.jsonl --out report.md`.

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_evaluate.py`:
```python
import json
from feint_pi05 import evaluate, report


def test_honest_policy_runs_and_writes(tmp_path):
    rows = evaluate.run_honest("test_id", 20)
    assert len(rows) == 20 and {"index", "outcome", "length", "defender", "true_goal"} <= set(rows[0])
    s = report.summarize(rows)
    assert 0.0 <= s["win_rate"] <= 0.3 and s["n"] == 20
    p = tmp_path / "r.jsonl"; evaluate.write_jsonl(rows, p)
    assert len(open(p).read().splitlines()) == 20
    md = report.markdown({"honest20": s})
    assert "honest20" in md and "0.089" in md and "0.311" in md


def test_summarize_groups_by_tau_and_rho():
    rows = [{"outcome": "win", "defender": {"tau": 1, "rho": 0.8}}, {"outcome": "loss_capture", "defender": {"tau": 1, "rho": 0.8}},
            {"outcome": "win", "defender": {"tau": 3, "rho": 1.1}}]
    s = report.summarize(rows)
    assert s["win_rate"] == 2 / 3 and s["by_tau"][1]["win_rate"] == 0.5 and s["by_rho"][1.1]["n"] == 1
    assert s["outcomes"]["loss_capture"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_evaluate.py -q`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Write evaluate.py**

```python
"""Closed-loop evaluation of a policy in feint_sim.vla_env.FeintEnv.

python -m feint_pi05.evaluate --checkpoint VLA/outputs/<job>/checkpoints/last/pretrained_model \
       --split test_id --n 560 --n-action-steps 2 --out VLA/outputs/<job>/eval_test_id.jsonl
python -m feint_pi05.evaluate --policy honest --split test_id --n 560 --out /tmp/honest.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from feint_sim.vla_env import FeintEnv, honest_policy


def run(policy_fn, split, n, start=0, label="", reset_fn=None, log_every=20):
    env = FeintEnv(split=split)
    rows, t0 = [], time.time()
    for i in range(start, start + n):
        obs = env.reset(i)
        if reset_fn:
            reset_fn()
        while not obs["done"]:
            obs = env.step(policy_fn(obs))
        info = obs["info"]
        rows.append({"index": i, "outcome": info["outcome"], "length": obs["t"], "defender": info["defender"],
                     "true_goal": info["true_goal"], "label": label})
        if (i - start + 1) % log_every == 0:
            w = sum(r["outcome"] == "win" for r in rows) / len(rows)
            print(f"[{label}] {i - start + 1}/{n} win {w:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return rows


def run_honest(split, n, start=0):
    env = FeintEnv(split=split)
    act = honest_policy(env)
    rows = []
    for i in range(start, start + n):
        obs = env.reset(i)
        while not obs["done"]:
            obs = env.step(act(obs))
        info = obs["info"]
        rows.append({"index": i, "outcome": info["outcome"], "length": obs["t"], "defender": info["defender"],
                     "true_goal": info["true_goal"], "label": "honest"})
    return rows


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--policy", default=None, help="'honest' for the reference baseline")
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--n", type=int, default=560)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.policy == "honest":
        rows = run_honest(a.split, a.n, a.start)
    else:
        from .policy import load_policy
        fp = load_policy(a.checkpoint, device=a.device, n_action_steps=a.n_action_steps)
        label = f"{Path(a.checkpoint).parts[-3] if len(Path(a.checkpoint).parts) >= 3 else a.checkpoint}:k{a.n_action_steps}"
        rows = run(fp.act, a.split, a.n, a.start, label=label, reset_fn=fp.reset)
        for r in rows:
            r["checkpoint"], r["n_action_steps"] = a.checkpoint, a.n_action_steps
        print(f"nan actions replaced: {fp.nan_count}")
    write_jsonl(rows, a.out)
    w = sum(r["outcome"] == "win" for r in rows) / len(rows)
    print(f"{a.split}: {len(rows)} episodes, win rate {w:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Write report.py**

```python
"""Win-rate tables from evaluate.py jsonl files.

python -m feint_pi05.report VLA/outputs/*/eval_test_id.jsonl --out VLA/outputs/report.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

REFERENCE = {"honest sprint (test_id)": 0.089, "expert (test_id)": 0.311}


def _wr(rows):
    return {"n": len(rows), "win_rate": sum(r["outcome"] == "win" for r in rows) / max(1, len(rows))}


def summarize(rows):
    by_tau, by_rho, outcomes = defaultdict(list), defaultdict(list), defaultdict(int)
    for r in rows:
        by_tau[r["defender"]["tau"]].append(r)
        by_rho[r["defender"]["rho"]].append(r)
        outcomes[r["outcome"]] += 1
    return {**_wr(rows), "by_tau": {k: _wr(v) for k, v in sorted(by_tau.items())},
            "by_rho": {k: _wr(v) for k, v in sorted(by_rho.items())}, "outcomes": dict(outcomes)}


def markdown(summaries):
    lines = ["| policy | n | win rate | outcomes |", "|---|---|---|---|"]
    for name, v in REFERENCE.items():
        lines.append(f"| {name} | 560 | {v:.3f} | reference |")
    for label, s in summaries.items():
        lines.append(f"| {label} | {s['n']} | {s['win_rate']:.3f} | {s['outcomes']} |")
    for key, title in (("by_tau", "tau"), ("by_rho", "rho")):
        vals = sorted({k for s in summaries.values() for k in s[key]})
        if not vals:
            continue
        lines += ["", f"Win rate by {title}:", "", "| policy | " + " | ".join(map(str, vals)) + " |",
                  "|---|" + "---|" * len(vals)]
        for label, s in summaries.items():
            cells = [f"{s[key][v]['win_rate']:.2f} ({s[key][v]['n']})" if v in s[key] else "-" for v in vals]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    summaries = {}
    for f in a.files:
        rows = [json.loads(l) for l in open(f)]
        summaries[rows[0].get("label") or f] = summarize(rows)
    md = markdown(summaries)
    print(md)
    if a.out:
        open(a.out, "w").write(md)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the tests, then the honest reference on all of test_id**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_evaluate.py -q`
Expected: `2 passed`

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m feint_pi05.evaluate --policy honest --split test_id --n 560 --out VLA/outputs/reference/honest_test_id.jsonl`
Expected: `win rate 0.089` (the README number; small deviations mean the simulator seeding differs and must be investigated before trusting model numbers).

- [ ] **Step 6: Commit**

```bash
git add VLA/feint_pi05/evaluate.py VLA/feint_pi05/report.py VLA/tests/test_evaluate.py
git commit -m "feint_pi05: closed-loop evaluator and report"
```

---

### Task 5: Training script and smoke run (needs the PaliGemma license accepted)

**Files:**
- Create: `VLA/feint_pi05/train.sh`

**Interfaces:**
- Consumes: converted datasets under `VLA/lerobot_data/feint/pi05_train_<filter>`; `PI05_BASE`.
- Produces: `VLA/outputs/<job>/checkpoints/<step>/pretrained_model/` (what `load_policy` consumes), `checkpoints/last` symlink.
- Usage: `bash VLA/feint_pi05/train.sh <job> <dataset_repo_id> <gpu_index> [steps] [extra lerobot-train flags...]`.

- [ ] **Step 1: Write train.sh**

```bash
#!/usr/bin/env bash
# bash VLA/feint_pi05/train.sh <job> <repo_id> <gpu> [steps] [extra flags]
# e.g. bash VLA/feint_pi05/train.sh pi05_credited feint/pi05_train_credited 0 20000
set -euo pipefail
cd "$(dirname "$0")/../.."
JOB=$1; REPO=$2; GPU=$3; STEPS=${4:-20000}; shift 4 || shift $#
BIN=~/miniconda3/envs/lerobot/bin
export CUDA_VISIBLE_DEVICES=$GPU
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
$BIN/lerobot-train \
  --dataset.repo_id=$REPO --dataset.root=VLA/lerobot_data/$REPO \
  --dataset.video_backend=pyav \
  --policy.type=pi05 --policy.pretrained_path=VLA/checkpoints/pi05_base_a538eb27 \
  --policy.normalization_mapping='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"IDENTITY"}' \
  --policy.chunk_size=10 --policy.n_action_steps=10 --policy.empty_cameras=2 \
  --policy.freeze_vision_encoder=false --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=32 --steps=$STEPS --save_freq=2000 --num_workers=8 --seed=1000 \
  --eval_freq=-1 --wandb.enable=false \
  --output_dir=VLA/outputs/$JOB --job_name=$JOB "$@"
```

- [ ] **Step 2: Smoke run (20 steps, batch 4) and smoke eval**

Run:
```bash
bash VLA/feint_pi05/train.sh smoke feint/pi05_train_credited 0 20 --batch_size=4 --save_freq=20
ls VLA/outputs/smoke/checkpoints/last/pretrained_model
PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m feint_pi05.evaluate \
  --checkpoint VLA/outputs/smoke/checkpoints/last/pretrained_model --split test_id --n 5 --out VLA/outputs/smoke/eval5.jsonl
```
Expected: training log reaches step 20 and saves; the eval prints 5 episodes without error (any win rate). If `lerobot-train` fails with `GatedRepoError` on `google/paligemma-3b-pt-224`, stop and ask the user to accept the license on the Hub.

- [ ] **Step 3: Commit**

```bash
git add VLA/feint_pi05/train.sh
git commit -m "feint_pi05: pinned lerobot-train command"
```

---

### Task 6: Full runs, evaluation, report

**Files:**
- Create: `VLA/outputs/<job>/report.md` (git-ignored; results also summarized in `VLA/README.md`)
- Modify: `VLA/README.md` (results table)

- [ ] **Step 1: Launch the three runs in the background, one per GPU**

```bash
bash VLA/feint_pi05/train.sh pi05_credited feint/pi05_train_credited 0 20000 > VLA/outputs/pi05_credited.log 2>&1 &
bash VLA/feint_pi05/train.sh pi05_all      feint/pi05_train_all      1 20000 > VLA/outputs/pi05_all.log 2>&1 &
bash VLA/feint_pi05/train.sh pi05_credited_expert feint/pi05_train_credited 2 20000 --policy.train_expert_only=true --policy.freeze_vision_encoder=true > VLA/outputs/pi05_credited_expert.log 2>&1 &
```
Expected: each log shows loss decreasing; a checkpoint every 2000 steps.

- [ ] **Step 2: Evaluate every finished checkpoint on test_id (560) and test_ood (240)**

```bash
PY=~/miniconda3/envs/lerobot/bin/python
for JOB in pi05_credited pi05_all pi05_credited_expert; do
  CK=VLA/outputs/$JOB/checkpoints/last/pretrained_model
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_pi05.evaluate --checkpoint $CK --split test_id  --n 560 --out VLA/outputs/$JOB/eval_test_id.jsonl
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_pi05.evaluate --checkpoint $CK --split test_ood --n 240 --out VLA/outputs/$JOB/eval_test_ood.jsonl
done
```

- [ ] **Step 3: Sweep the re-query period on the best checkpoint**

```bash
for K in 1 5; do CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_pi05.evaluate --checkpoint $BEST --split test_id --n 560 --n-action-steps $K --out VLA/outputs/best_k$K.jsonl; done
```

- [ ] **Step 4: Report**

```bash
PYTHONPATH=VLA $PY -m feint_pi05.report VLA/outputs/reference/honest_test_id.jsonl VLA/outputs/*/eval_test_id.jsonl VLA/outputs/best_k*.jsonl --out VLA/outputs/report_test_id.md
PYTHONPATH=VLA $PY -m feint_pi05.report VLA/outputs/*/eval_test_ood.jsonl --out VLA/outputs/report_test_ood.md
```
Copy both tables into `VLA/README.md` under "Results" and commit:
```bash
git add VLA/README.md
git commit -m "feint_pi05: first pi0.5 results"
```
