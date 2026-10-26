# Feint-Sim Cosmos-Reason2 Reasoning VLA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train an Alpamayo-style reasoning VLA (Cosmos-Reason2-2B backbone writes chain-of-causation text + discrete action tokens; a flow-matching expert reading the VLM KV cache emits the (8, 2) action chunk) on the feint-sim dataset, and evaluate closed-loop win rate plus reasoning metrics.

**Architecture:** `VLA/feint_cr2/` wraps the `alpamayo1_5` library (model class `Alpamayo1_5`: Qwen3-VL VLM + expert + flow matching). We add a 2-D velocity action space, a chat-example builder that writes `<|cot_start|>…<|cot_end|><|traj_future_start|><i..>x16<|traj_future_end|>` into the assistant turn, a ported two-stage training forward, a HF `Trainer` script, and a policy adapter for the existing `feint_pi05.evaluate` harness.

**Tech Stack:** conda env `cosmos` (Python 3.12, torch 2.8.0 cu128, transformers 4.57.1, alpamayo1_5 @ `36aeb4c5938cbc2eb2aed33b22434773da4ab639`, hydra-core, einops, accelerate, pillow, pytest), `feint_sim` 1.6.0, existing `VLA/feint_pi05` evaluate/report.

Spec: `docs/superpowers/specs/2026-10-26-feint-cosmos-reason2-vla-design.md`.

## Global Constraints

- Python: `PY=~/miniconda3/envs/cosmos/bin/python`. Run from `/home/mkim229/ToM`. Never bare `python3`; never the `env_isaaclab` or `lerobot` envs for this package (the lerobot env has a patched transformers 4.53 that cannot load Qwen3-VL).
- Do not modify files outside `VLA/` and `docs/superpowers/`. Commit only files under those two paths; never `git add data/`.
- Dataset root: `data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24` (already extracted).
- Backbone `nvidia/Cosmos-Reason2-2B` is gated. The user must accept at https://huggingface.co/nvidia/Cosmos-Reason2-2B (account `kjmin0125`). Tasks 1 to 3 do not need it; Task 4 onward does.
- Action space: `(8, 2)`, bounds `[-1, 1]`, `traj_vocab_size = 256`, `tokens_per_future_traj = 16`, `tokens_per_history_traj = 0`.
- Images: `min_pixels = max_pixels = 65536` (256x256) so every example has the same number of vision tokens.
- Token markers come from `alpamayo1_5.models.base_model.SPECIAL_TOKENS` (`<|cot_start|>`, `<|cot_end|>`, `<|traj_future_start|>`, `<|traj_future_end|>`) and discrete tokens are `<i0>`..`<i255>`; the model config must use `add_special_tokens = True`.
- Facts verified on 2026-10-26 about `alpamayo1_5` (commit above):
  - `ReasoningVLAConfig(vlm_name_or_path, vlm_backend="qwenvl3", traj_tokenizer_cfg, hist_traj_tokenizer_cfg, traj_vocab_size, tokens_per_history_traj, tokens_per_future_traj, model_dtype, attn_implementation, min_pixels, max_pixels, add_special_tokens)`; it builds the processor at construction and records `vocab_size`, `traj_token_start_idx`, `traj_token_ids`.
  - `Alpamayo1_5Config(diffusion_cfg, action_space_cfg, action_in_proj_cfg, action_out_proj_cfg, expert_cfg, keep_same_dtype, expert_non_causal_attention, ...)`; `Alpamayo1_5.from_pretrained_submodules(config)` loads the VLM with `Qwen3VLForConditionalGeneration.from_pretrained(config.vlm_name_or_path)` and resizes embeddings to the extended vocabulary.
  - `Alpamayo1_5` instantiates `self.expert = AutoModel.from_config(text_config with expert_cfg overrides)`, `self.action_space = hydra.instantiate(action_space_cfg)`, `self.diffusion = hydra.instantiate(diffusion_cfg, x_dims=action_space.get_action_space_dims())`, `self.action_in_proj = hydra.instantiate(action_in_proj_cfg, in_dims=..., out_dim=hidden)`, `self.action_out_proj = hydra.instantiate(action_out_proj_cfg, in_features=hidden, out_features=dims[-1])`.
  - `sample_trajectories_from_data_with_vlm_rollout(data, top_p, top_k, temperature, num_traj_samples, num_traj_sets, diffusion_kwargs, return_extra=...)` expects `data = {"ego_history_xyz": (B,1,T,3), "ego_history_rot": (B,1,T,3,3), "tokenized_data": {input_ids, attention_mask, pixel_values, image_grid_thw}}`, calls `self.fuse_traj_tokens(input_ids, ...)`, generates until `<|traj_future_start|>`, runs the expert on the KV cache, then `self.action_space.action_to_traj(sampled_action, hist_xyz[:, -1], hist_rot[:, -1])` and returns `(pred_xyz, pred_rot)` or `(pred_xyz, pred_rot, extra)` with `extra` holding decoded text per sample.
  - `ActionSpace` abstract methods: `traj_to_action(traj_history_xyz, traj_history_rot, traj_future_xyz, traj_future_rot)`, `action_to_traj(action, traj_history_xyz, traj_history_rot) -> (xyz, rot)`, `get_action_space_dims()`, optional `is_within_bounds(action)`.
  - Stage-2 training forward (ported from `alpamayo-recipes/recipes/alpamayo1_5_sft/models/sft_alpamayo_r1.py`): run `self.vlm(input_ids, labels, use_cache=True, pixel_values, image_grid_thw)` under `torch.no_grad()` when the VLM is frozen; find the last `<|traj_future_start|>` index; `kv_cache = vlm_outputs.past_key_values; kv_cache.crop(idx + 1)`; detach `layer.keys / layer.values` for every `kv_cache.layers`; position ids = `arange(n_tokens) + vlm_outputs.rope_deltas + kv_cache.get_seq_length()` repeated to shape `(3, B, n)`; `self.expert(inputs_embeds=action_in_proj(noisy_x, timesteps), position_ids=..., past_key_values=kv_cache, attention_mask=None, use_cache=True, is_causal=False)`; `pred = action_out_proj(last_hidden[:, -n:])`; loss = `self.diffusion.compute_loss_from_pred(training_data, pred)` where `training_data = self.diffusion.construct_training_data(action)`.
  - `ExpertLogitsProcessor` masks `<i..>` tokens during generation, so at inference the VLM writes reasoning and stops at `<|traj_future_start|>`.

---

### Task 1: Environment and package scaffold

**Files:**
- Create: `VLA/feint_cr2/__init__.py`, `VLA/feint_cr2/paths.py`, `VLA/feint_cr2/setup_env.sh`, `VLA/tests/test_cr2_paths.py`
- Modify: `VLA/.gitignore` (add `cr2_data/`), `VLA/README.md` (add a "feint_cr2" section with the commands from this plan)

**Interfaces:**
- Produces: `feint_cr2.paths.DATASET_ROOT`, `CACHE_ROOT` (`VLA/cr2_data`), `OUTPUTS_ROOT` (`VLA/outputs`), `BACKBONE` (`VLA/checkpoints/Cosmos-Reason2-2B` if it exists, else the Hub id `nvidia/Cosmos-Reason2-2B`), env overrides `FEINT_DATASET_ROOT`, `FEINT_CR2_CACHE`, `FEINT_OUTPUTS`, `FEINT_CR2_BACKBONE`; `ALPAMAYO_COMMIT = "36aeb4c5938cbc2eb2aed33b22434773da4ab639"`.

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_cr2_paths.py`:
```python
from pathlib import Path
from feint_cr2 import paths


def test_dataset_root_has_samples():
    assert (paths.DATASET_ROOT / "samples" / "val.jsonl.gz").is_file()


def test_roots_absolute_and_backbone_named():
    for p in (paths.DATASET_ROOT, paths.CACHE_ROOT, paths.OUTPUTS_ROOT):
        assert isinstance(p, Path) and p.is_absolute()
    assert "Cosmos-Reason2-2B" in str(paths.BACKBONE)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m pytest VLA/tests/test_cr2_paths.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'feint_cr2'` (the lerobot env is fine for this file-only test until the cosmos env exists).

- [ ] **Step 3: Write the package files**

`VLA/feint_cr2/__init__.py`: empty.

`VLA/feint_cr2/paths.py`:
```python
"""Locations for the Cosmos-Reason2 reasoning VLA. Absolute paths; env vars override."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VLA_ROOT = REPO_ROOT / "VLA"
ALPAMAYO_COMMIT = "36aeb4c5938cbc2eb2aed33b22434773da4ab639"
BACKBONE_ID = "nvidia/Cosmos-Reason2-2B"


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


DATASET_ROOT = _env("FEINT_DATASET_ROOT", REPO_ROOT / "data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24")
CACHE_ROOT = _env("FEINT_CR2_CACHE", VLA_ROOT / "cr2_data")
OUTPUTS_ROOT = _env("FEINT_OUTPUTS", VLA_ROOT / "outputs")
_local_backbone = VLA_ROOT / "checkpoints" / "Cosmos-Reason2-2B"
BACKBONE = os.environ.get("FEINT_CR2_BACKBONE") or (str(_local_backbone) if (_local_backbone / "config.json").exists() else BACKBONE_ID)
```

`VLA/feint_cr2/setup_env.sh`:
```bash
#!/usr/bin/env bash
# One-time setup for VLA/feint_cr2: conda env `cosmos`, pinned deps, alpamayo1_5, backbone download. Re-runnable.
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV=~/miniconda3/envs/cosmos
[ -x "$ENV/bin/python" ] || conda create -y -n cosmos python=3.12
$ENV/bin/pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
$ENV/bin/pip install -q transformers==4.57.1 accelerate einops hydra-core pillow pytest huggingface_hub qwen-vl-utils
$ENV/bin/pip install -q "git+https://github.com/NVlabs/alpamayo1.5@36aeb4c5938cbc2eb2aed33b22434773da4ab639"
$ENV/bin/pip install -q flash-attn --no-build-isolation || echo "flash-attn unavailable: run with --attn sdpa"
$ENV/bin/pip install -q -e VLA/sim_code/feint-sim-1.6.0
# backbone (gated: accept https://huggingface.co/nvidia/Cosmos-Reason2-2B first)
if $ENV/bin/python -c "from huggingface_hub import hf_hub_download as d; d('nvidia/Cosmos-Reason2-2B','config.json')" 2>/dev/null; then
  [ -f VLA/checkpoints/Cosmos-Reason2-2B/config.json ] || $ENV/bin/hf download nvidia/Cosmos-Reason2-2B --local-dir VLA/checkpoints/Cosmos-Reason2-2B
else
  echo "No access to nvidia/Cosmos-Reason2-2B yet. Accept the gate at https://huggingface.co/nvidia/Cosmos-Reason2-2B and re-run."
fi
$ENV/bin/python -c "import torch, transformers, alpamayo1_5; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
```

Append `cr2_data/` to `VLA/.gitignore`. Add to `VLA/README.md` a section `## feint_cr2 (Cosmos-Reason2 reasoning VLA)` listing: `bash VLA/feint_cr2/setup_env.sh`, the test command, `build-cache`, `train --stage 1/2`, `evaluate`, `metrics` commands exactly as written in Tasks 4 to 8.

- [ ] **Step 4: Run the env script and the test**

Run: `bash VLA/feint_cr2/setup_env.sh && PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_paths.py -q`
Expected: the version line prints `torch 2.8.0 transformers 4.57.1 cuda True`; `2 passed`. If the gate is not accepted the script prints the acceptance URL and still exits 0.

- [ ] **Step 5: Commit**

```bash
git add VLA/.gitignore VLA/README.md VLA/feint_cr2 VLA/tests/test_cr2_paths.py docs/superpowers/plans/2026-10-26-feint-cosmos-reason2-vla.md
git commit -m "feint_cr2: scaffold, paths, cosmos env setup"
```

---

### Task 2: Chain-of-causation text builder and parser

**Files:**
- Create: `VLA/feint_cr2/coc.py`, `VLA/tests/test_coc.py`

**Interfaces:**
- Produces: `build_coc(sample: dict) -> str` (three lines joined by `\n`), `parse_coc(text: str) -> dict` with keys `decision` (mode string or `None`), `side` (`"left"`, `"right"`, `"decoy"` or `None`), `defender` (`{"committed": "left"|"right"|"none"|None, "deceived": bool|None, "lag": int|None, "mode": "GUARD"|"ENGAGE"|None, "cut_safe": bool|None}`), `because` (str or `None`). Side vocabulary: `L -> "left"`, `R -> "right"`.
- `decision_side(sample) -> str | None`: for JAB/CUT the side of the matching element of `episode.sequence` (e.g. `H-J(L)-C-H`: JAB -> `left`; CUT has no explicit side in the sequence, so use the sign of `action[0]` relative to the attacker's heading: `cx < 0 -> "left"`, else `"right"`), for MISDIRECT `"decoy"`, otherwise `None`.

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_coc.py`:
```python
import gzip, json
from feint_cr2 import coc, paths


def _val_samples(n=400):
    out = []
    with gzip.open(paths.DATASET_ROOT / "samples/val.jsonl.gz", "rt") as f:
        for line in f:
            out.append(json.loads(line))
            if len(out) == n:
                break
    return out


def test_build_has_three_lines_and_parses_back():
    for s in _val_samples():
        text = coc.build_coc(s)
        lines = text.split("\n")
        assert len(lines) == 3 and lines[0].startswith("Decision: ") and lines[1].startswith("Defender: ") and lines[2].startswith("Because: ")
        p = coc.parse_coc(text)
        assert p["decision"] == s["mode"]
        assert p["defender"]["committed"] == {"L": "left", "R": "right", "none": "none"}[s["tom"]["def_committed_side"]]
        assert p["defender"]["deceived"] == bool(s["tom"]["def_deceived"])
        assert p["defender"]["lag"] == int(s["tom"]["tau_hat"])
        assert p["defender"]["mode"] == s["tom"]["def_mode_hat"]
        assert p["defender"]["cut_safe"] == bool(s["tom"]["cut_now_safe"])
        assert p["because"] == s["reasoning"]


def test_jab_side_comes_from_sequence():
    s = next(x for x in _val_samples(3000) if x["mode"] == "JAB")
    assert coc.decision_side(s) in ("left", "right")
    assert coc.parse_coc(coc.build_coc(s))["side"] == coc.decision_side(s)


def test_parser_tolerates_missing_because():
    p = coc.parse_coc("Decision: HONEST\nDefender: none, not deceived, lag ~2, GUARD, cut unsafe")
    assert p["decision"] == "HONEST" and p["side"] is None and p["because"] is None and p["defender"]["lag"] == 2
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_coc.py -q`
Expected: FAIL, `ImportError: cannot import name 'coc'`

- [ ] **Step 3: Write coc.py**

```python
"""Chain-of-causation text for one dataset step, built only from what the expert itself believed.

Decision: CUT right
Defender: left, deceived, lag ~3, ENGAGE, cut safe
Because: It has bought the fake; the lane is open. ...
"""
from __future__ import annotations

import re

SIDE = {"L": "left", "R": "right", "none": "none"}
_SEQ_SIDE = re.compile(r"J\(([LR])\)")


def decision_side(sample):
    mode = sample["mode"]
    if mode == "MISDIRECT":
        return "decoy"
    if mode == "JAB":
        m = _SEQ_SIDE.search(sample["episode"]["sequence"])
        return SIDE[m.group(1)] if m else ("left" if sample["action"][0] < 0 else "right")
    if mode == "CUT":
        return "left" if sample["action"][0] < 0 else "right"
    return None


def build_coc(sample):
    t = sample["tom"]
    side = decision_side(sample)
    decision = sample["mode"] + (f" {side}" if side else "")
    defender = (f"{SIDE[t['def_committed_side']]}, {'deceived' if t['def_deceived'] else 'not deceived'}, "
                f"lag ~{int(t['tau_hat'])}, {t['def_mode_hat']}, cut {'safe' if t['cut_now_safe'] else 'unsafe'}")
    return f"Decision: {decision}\nDefender: {defender}\nBecause: {sample['reasoning']}"


_DEF = re.compile(r"Defender:\s*(\w+),\s*(not deceived|deceived),\s*lag ~(\d+),\s*(GUARD|ENGAGE),\s*cut (safe|unsafe)")


def parse_coc(text):
    out = {"decision": None, "side": None,
           "defender": {"committed": None, "deceived": None, "lag": None, "mode": None, "cut_safe": None},
           "because": None}
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith("Decision:"):
            parts = line[len("Decision:"):].split()
            if parts:
                out["decision"] = parts[0]
                out["side"] = parts[1] if len(parts) > 1 and parts[1] in ("left", "right", "decoy") else None
        elif line.startswith("Defender:"):
            m = _DEF.match(line)
            if m:
                out["defender"] = {"committed": m.group(1), "deceived": m.group(2) == "deceived",
                                   "lag": int(m.group(3)), "mode": m.group(4), "cut_safe": m.group(5) == "safe"}
        elif line.startswith("Because:"):
            out["because"] = line[len("Because:"):].strip()
    return out
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_coc.py -q`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add VLA/feint_cr2/coc.py VLA/tests/test_coc.py
git commit -m "feint_cr2: chain-of-causation text builder and parser"
```

---

### Task 3: Action space and quantization

**Files:**
- Create: `VLA/feint_cr2/action_space.py`, `VLA/tests/test_cr2_action_space.py`

**Interfaces:**
- Produces: `FeintVelocityActionSpace(ActionSpace)` with `n_steps=8`, `get_action_space_dims() -> (8, 2)`, `traj_to_action(hist_xyz, hist_rot, fut_xyz, fut_rot) -> fut_xyz[..., :2]` (the chunk is passed in as "future xyz" with a zero z column), `action_to_traj(action, hist_xyz, hist_rot) -> (xyz with zero z, identity rotations)`, `is_within_bounds(action)` = all step norms <= 1 + 1e-6.
- `quantize(chunk: np.ndarray (8,2), num_bins=256) -> list[int] (16)`, `dequantize(ids: list[int], num_bins=256) -> np.ndarray (8,2)`; `NUM_BINS = 256`, `N_STEPS = 8`, `ACTION_DIM = 2`.
- Hydra target string for configs: `"feint_cr2.action_space.FeintVelocityActionSpace"`.

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_cr2_action_space.py`:
```python
import numpy as np, torch
from feint_cr2 import action_space as A


def test_quantize_roundtrip_error_small():
    rng = np.random.default_rng(0)
    for _ in range(50):
        chunk = rng.uniform(-1, 1, size=(8, 2))
        ids = A.quantize(chunk)
        assert len(ids) == 16 and all(0 <= i < 256 for i in ids)
        assert np.abs(A.dequantize(ids) - chunk).max() <= 1 / 255 + 1e-9


def test_action_space_dims_and_roundtrip():
    sp = A.FeintVelocityActionSpace()
    assert sp.get_action_space_dims() == (8, 2)
    chunk = torch.rand(4, 8, 2) * 2 - 1
    fut_xyz = torch.cat([chunk, torch.zeros(4, 8, 1)], -1)
    act = sp.traj_to_action(None, None, fut_xyz, None)
    assert torch.allclose(act, chunk)
    xyz, rot = sp.action_to_traj(act, torch.zeros(4, 1, 3), torch.eye(3).expand(4, 1, 3, 3))
    assert torch.allclose(xyz[..., :2], chunk) and tuple(rot.shape) == (4, 8, 3, 3)


def test_bounds():
    sp = A.FeintVelocityActionSpace()
    ok = torch.tensor([[[0.6, 0.8]] * 8]); bad = torch.tensor([[[0.9, 0.9]] * 8])
    assert sp.is_within_bounds(ok).item() and not sp.is_within_bounds(bad).item()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_action_space.py -q`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Write action_space.py**

```python
"""(8, 2) desired-velocity chunk in the arena frame, |a| <= 1, as an alpamayo1_5 ActionSpace."""
from __future__ import annotations

import numpy as np
import torch
from alpamayo1_5.action_space.action_space import ActionSpace

N_STEPS, ACTION_DIM, NUM_BINS = 8, 2, 256


def quantize(chunk, num_bins=NUM_BINS):
    a = np.clip(np.asarray(chunk, dtype=np.float64).reshape(N_STEPS, ACTION_DIM), -1, 1)
    return [int(v) for v in np.rint((a + 1) / 2 * (num_bins - 1)).reshape(-1)]


def dequantize(ids, num_bins=NUM_BINS):
    a = np.asarray(ids, dtype=np.float64).reshape(N_STEPS, ACTION_DIM)
    return a / (num_bins - 1) * 2 - 1


class FeintVelocityActionSpace(ActionSpace):
    def __init__(self, n_steps: int = N_STEPS):
        super().__init__()
        self.n_steps = n_steps

    def get_action_space_dims(self):
        return (self.n_steps, ACTION_DIM)

    def traj_to_action(self, traj_history_xyz, traj_history_rot, traj_future_xyz, traj_future_rot, *a, **k):
        return traj_future_xyz[..., :ACTION_DIM]

    def action_to_traj(self, action, traj_history_xyz, traj_history_rot, *a, **k):
        xyz = torch.cat([action, torch.zeros_like(action[..., :1])], dim=-1)
        rot = torch.eye(3, device=action.device, dtype=action.dtype).expand(*action.shape[:-1], 3, 3)
        return xyz, rot

    def is_within_bounds(self, action):
        return (action.norm(dim=-1) <= 1 + 1e-6).all(dim=-1)
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_action_space.py -q`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add VLA/feint_cr2/action_space.py VLA/tests/test_cr2_action_space.py
git commit -m "feint_cr2: velocity-chunk action space and quantizer"
```

---

### Task 4: Data adapter, tokenization, cache (needs the backbone processor)

**Files:**
- Create: `VLA/feint_cr2/data.py`, `VLA/tests/test_cr2_data.py`

**Interfaces:**
- Produces:
  - `load_processor(backbone=paths.BACKBONE) -> (processor, tokenizer)`: `AutoProcessor.from_pretrained(backbone, min_pixels=65536, max_pixels=65536)`, then adds `<i0>..<i255>` and `SPECIAL_TOKENS` exactly as `ReasoningVLAConfig._build_processor` does (so ids match the model), returns both.
  - `user_text(instruction, state) -> str`, `assistant_text(sample) -> str` = `f"{SPECIAL_TOKENS['cot_start']}{build_coc(sample)}{SPECIAL_TOKENS['cot_end']}{SPECIAL_TOKENS['traj_future_start']}" + "".join(f"<i{k}>" for k in quantize(sample['action_chunk'])) + SPECIAL_TOKENS['traj_future_end']`.
  - `messages(image_path_or_pil, instruction, state, assistant=None) -> list[dict]` in Qwen chat format (`{"role": "user", "content": [{"type": "image", "image": ...}, {"type": "text", "text": ...}]}`, plus the assistant turn when given).
  - `encode_example(processor, tokenizer, sample, dataset_root) -> dict` with `input_ids (L,) int64`, `labels (L,)` (= input_ids where the assistant turn is, `-100` elsewhere), `pixel_values`, `image_grid_thw`, `action_chunk (8,2) float32`, `meta {split, episode_id, t, mode}`. The assistant prefix length is found by tokenizing the same messages without the assistant turn and with `add_generation_prompt=True`.
  - `build_cache(split, filter, out_dir, max_episodes=None, shard_size=2000)` writes `shard_XXXX.pt` lists of examples and `index.json` (counts, filter, backbone); `CachedDataset(out_dir)` torch Dataset; `collate(examples, pad_id) -> batch` with left padding (`padding_side = left`, as Alpamayo), `attention_mask`, stacked `pixel_values`/`image_grid_thw`, `action_chunk (B,8,2)`.
  - CLI: `python -m feint_cr2.data build-cache --split train --filter credited [--max-episodes N]` -> `VLA/cr2_data/<split>_<filter>/`.
- Consumes: `feint_pi05.convert.iter_episodes` and `FILTERS` (import from `feint_pi05.convert`; both packages are on `PYTHONPATH=VLA`), `feint_cr2.coc.build_coc`, `feint_cr2.action_space.quantize`.

- [ ] **Step 1: Write the failing test**

`VLA/tests/test_cr2_data.py`:
```python
import json, pytest, torch
from feint_cr2 import data, paths
from feint_cr2.action_space import dequantize
from alpamayo1_5.models.base_model import SPECIAL_TOKENS

pytestmark = pytest.mark.skipif(not str(paths.BACKBONE).startswith("/"), reason="backbone not downloaded")


@pytest.fixture(scope="module")
def proc():
    return data.load_processor()


def test_vocab_extended(proc):
    processor, tok = proc
    assert tok.convert_tokens_to_ids("<i255>") - tok.convert_tokens_to_ids("<i0>") == 255
    assert tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_start"]) != tok.unk_token_id


def test_encode_example_masks_and_tokens(proc):
    processor, tok = proc
    from feint_pi05.convert import iter_episodes
    ep_id, samples = next(iter_episodes("val"))
    exs = [data.encode_example(processor, tok, s, paths.DATASET_ROOT) for s in samples[:3]]
    n_img = [(e["input_ids"] == tok.convert_tokens_to_ids("<|image_pad|>")).sum().item() for e in exs]
    assert len(set(n_img)) == 1 and n_img[0] > 0                 # constant vision token count
    e = exs[0]
    sup = e["labels"] != -100
    assert sup.sum() > 0 and not sup[: int(sup.nonzero()[0])].any()   # only the tail (assistant turn) is supervised
    ids = e["input_ids"].tolist()
    start, end = tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_start"]), tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_end"])
    i, j = ids.index(start), ids.index(end)
    assert j - i - 1 == 16
    i0 = tok.convert_tokens_to_ids("<i0>")
    chunk = dequantize([k - i0 for k in ids[i + 1:j]])
    assert abs(chunk - e["action_chunk"].numpy()).max() <= 1 / 255 + 1e-6
    assert e["labels"][i] == start                                    # markers are supervised too


def test_cache_roundtrip_and_collate(tmp_path, proc):
    processor, tok = proc
    info = data.build_cache("val", "all", tmp_path / "c", max_episodes=2, processor_and_tokenizer=proc)
    ds = data.CachedDataset(tmp_path / "c")
    assert info["steps"] == len(ds) and json.load(open(tmp_path / "c/index.json"))["steps"] == len(ds)
    b = data.collate([ds[0], ds[1]], pad_id=tok.pad_token_id)
    assert b["input_ids"].shape[0] == 2 and b["attention_mask"].shape == b["input_ids"].shape
    assert b["action_chunk"].shape == (2, 8, 2) and b["labels"].shape == b["input_ids"].shape
    assert b["input_ids"][0, 0] == tok.pad_token_id or b["input_ids"][1, 0] == tok.pad_token_id or b["input_ids"].shape[1] == len(ds[0]["input_ids"])
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_data.py -q`
Expected: FAIL, `ImportError` (or all skipped if the backbone is not downloaded: then stop and get the gate accepted).

- [ ] **Step 3: Write data.py**

```python
"""Dataset step -> chat example with CoC reasoning and discrete action tokens; cache; collate.

python -m feint_cr2.data build-cache --split train --filter credited
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from alpamayo1_5.models.base_model import SPECIAL_TOKENS
from feint_pi05.convert import FILTERS, iter_episodes
from .action_space import NUM_BINS, quantize
from .coc import build_coc
from .paths import BACKBONE, CACHE_ROOT, DATASET_ROOT

IGNORE = -100
PIXELS = 256 * 256


def load_processor(backbone=BACKBONE):
    processor = AutoProcessor.from_pretrained(backbone, min_pixels=PIXELS, max_pixels=PIXELS)
    tok = processor.tokenizer
    tok.add_tokens([f"<i{v}>" for v in range(NUM_BINS)])
    tok.add_tokens(list(SPECIAL_TOKENS.values()), special_tokens=True)
    tok.padding_side = "left"
    return processor, tok


def user_text(instruction, state):
    x, y, th, v, om = state
    return f"{instruction}\nState: x={x:.3f} y={y:.3f} theta={th:.2f} v={v:.2f} omega={om:.2f}"


def assistant_text(sample):
    toks = "".join(f"<i{k}>" for k in quantize(sample["action_chunk"]))
    return (f"{SPECIAL_TOKENS['cot_start']}{build_coc(sample)}{SPECIAL_TOKENS['cot_end']}"
            f"{SPECIAL_TOKENS['traj_future_start']}{toks}{SPECIAL_TOKENS['traj_future_end']}")


def messages(image, instruction, state, assistant=None):
    m = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user_text(instruction, state)}]}]
    if assistant is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": assistant}]})
    return m


def _tokenize(processor, msgs, image, add_generation_prompt):
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
    return processor(text=[text], images=[image], return_tensors="pt")


def encode_example(processor, tokenizer, sample, dataset_root=DATASET_ROOT):
    image = Image.open(Path(dataset_root) / sample["image"]).convert("RGB")
    full = _tokenize(processor, messages(image, sample["instruction"], sample["state"], assistant_text(sample)), image, False)
    prompt = _tokenize(processor, messages(image, sample["instruction"], sample["state"]), image, True)
    ids = full["input_ids"][0]
    n_prompt = prompt["input_ids"].shape[1]
    labels = ids.clone(); labels[:n_prompt] = IGNORE
    return {"input_ids": ids, "labels": labels, "pixel_values": full["pixel_values"],
            "image_grid_thw": full["image_grid_thw"][0],
            "action_chunk": torch.tensor(sample["action_chunk"], dtype=torch.float32),
            "meta": {"split": sample["split"], "episode_id": sample["episode_id"], "t": sample["t"], "mode": sample["mode"]}}


def build_cache(split, filter, out_dir, max_episodes=None, shard_size=2000, processor_and_tokenizer=None, dataset_root=DATASET_ROOT):
    processor, tok = processor_and_tokenizer or load_processor()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    keep, shard, n_ep, n_step, n_shard = FILTERS[filter], [], 0, 0, 0
    def flush():
        nonlocal shard, n_shard
        if shard:
            torch.save(shard, out_dir / f"shard_{n_shard:04d}.pt"); n_shard += 1; shard = []
    for ep_id, samples in iter_episodes(split, dataset_root):
        if not keep(samples[0]["episode"]):
            continue
        if max_episodes is not None and n_ep >= max_episodes:
            break
        for s in sorted(samples, key=lambda s: s["t"]):
            shard.append(encode_example(processor, tok, s, dataset_root)); n_step += 1
            if len(shard) >= shard_size:
                flush()
        n_ep += 1
    flush()
    info = {"split": split, "filter": filter, "episodes": n_ep, "steps": n_step, "shards": n_shard, "backbone": str(BACKBONE)}
    json.dump(info, open(out_dir / "index.json", "w"))
    return info


class CachedDataset(torch.utils.data.Dataset):
    def __init__(self, root):
        self.items = []
        for p in sorted(Path(root).glob("shard_*.pt")):
            self.items.extend(torch.load(p))
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.items[i]


def collate(examples, pad_id):
    L = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), L), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), L), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(examples), L), dtype=torch.long)
    for i, e in enumerate(examples):                      # left padding
        n = len(e["input_ids"]); ids[i, L - n:] = e["input_ids"]; labels[i, L - n:] = e["labels"]; mask[i, L - n:] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask,
            "pixel_values": torch.cat([e["pixel_values"] for e in examples], 0),
            "image_grid_thw": torch.stack([e["image_grid_thw"] for e in examples], 0),
            "action_chunk": torch.stack([e["action_chunk"] for e in examples], 0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-cache")
    b.add_argument("--split", default="train"); b.add_argument("--filter", default="credited", choices=sorted(FILTERS))
    b.add_argument("--max-episodes", type=int, default=None); b.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else CACHE_ROOT / f"{a.split}_{a.filter}"
    print(json.dumps(build_cache(a.split, a.filter, out, a.max_episodes)))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_data.py -q`
Expected: `3 passed`. If the image token count differs between examples, inspect `image_grid_thw` and pin `min_pixels/max_pixels` so that a 256x256 image always maps to the same grid.

- [ ] **Step 5: Build the real caches (background, train/credited is ~50k examples)**

```bash
PY=~/miniconda3/envs/cosmos/bin/python
PYTHONPATH=VLA $PY -m feint_cr2.data build-cache --split train --filter credited
PYTHONPATH=VLA $PY -m feint_cr2.data build-cache --split val --filter all
```
Expected: `{"episodes": 1035, "steps": 50369, ...}` and `{"episodes": 360, "steps": 12614, ...}`. Check `du -sh VLA/cr2_data` afterwards (pixel tensors for 63k images at 256x256 are roughly 25 GB; if larger than 40 GB, store `pixel_values` as float16).

- [ ] **Step 6: Commit**

```bash
git add VLA/feint_cr2/data.py VLA/tests/test_cr2_data.py
git commit -m "feint_cr2: chat example builder, tokenization and cache"
```

---

### Task 5: Model: FeintVLA config/factory and two-stage training forward

**Files:**
- Create: `VLA/feint_cr2/model.py`, `VLA/tests/test_cr2_model_smoke.py`

**Interfaces:**
- Produces:
  - `make_config(backbone=paths.BACKBONE, attn="flash_attention_2"|"sdpa", expert_hidden=1024, expert_intermediate=2816) -> Alpamayo1_5Config` with: `vlm_name_or_path=backbone`, `vlm_backend="qwenvl3"`, `traj_vocab_size=256`, `tokens_per_history_traj=0`, `tokens_per_future_traj=16`, `min_pixels=max_pixels=65536`, `add_special_tokens=True`, `traj_tokenizer_cfg=None`, `hist_traj_tokenizer_cfg=None`, `action_space_cfg={"_target_": "feint_cr2.action_space.FeintVelocityActionSpace"}`, `diffusion_cfg={"_target_": "alpamayo1_5.diffusion.flow_matching.FlowMatching", "int_method": "euler", "x_dims": None}`, `action_in_proj_cfg={"_target_": "alpamayo1_5.models.action_in_proj.PerWaypointActionInProjV2", "hidden_size": 512, "max_freq": 100.0, "num_enc_layers": 2, "num_fourier_feats": 20}`, `action_out_proj_cfg={"_target_": "torch.nn.Linear"}`, `expert_cfg={"hidden_size": expert_hidden, "intermediate_size": expert_intermediate}` (heads and head_dim inherited so the expert can read the VLM KV cache), `expert_non_causal_attention=True`, `model_dtype="bfloat16"`.
  - `class FeintVLA(Alpamayo1_5)`: overrides `fuse_traj_tokens(input_ids, traj_data=None) -> input_ids` (no history tokens; the discrete future tokens are already in the text) and adds `forward(input_ids, attention_mask, pixel_values, image_grid_thw, labels=None, action_chunk=None, stage=1, stop_grad_from_vlm=True) -> {"loss", "vlm_loss", "flow_loss"}` implementing the two stages exactly as in Global Constraints (stage 1: VLM cross-entropy only, expert untouched; stage 2: VLM under `no_grad`, KV cache cropped at the last `<|traj_future_start|>` + 1 and detached, expert flow-matching loss on `action_chunk`).
  - `load_model(backbone_or_checkpoint, attn, device) -> FeintVLA`: `FeintVLA.from_pretrained_submodules(make_config(...))` for the Hub backbone, or `FeintVLA.from_pretrained(dir)` for our saved checkpoints (whose `config.json` carries the same config).
  - `set_trainable(model, stage)`: stage 1 -> VLM params trainable, expert/projections frozen; stage 2 -> the reverse.

- [ ] **Step 1: Write the failing smoke test (GPU, needs the backbone)**

`VLA/tests/test_cr2_model_smoke.py`:
```python
import pytest, torch
from feint_cr2 import data, model as M, paths

pytestmark = pytest.mark.skipif(not (str(paths.BACKBONE).startswith("/") and torch.cuda.is_available()), reason="needs backbone + GPU")


@pytest.fixture(scope="module")
def batch_and_model():
    processor, tok = data.load_processor()
    from feint_pi05.convert import iter_episodes
    _, samples = next(iter_episodes("val"))
    exs = [data.encode_example(processor, tok, s, paths.DATASET_ROOT) for s in samples[:2]]
    batch = {k: v.cuda() for k, v in data.collate(exs, tok.pad_token_id).items()}
    m = M.load_model(paths.BACKBONE, attn="sdpa", device="cuda")
    assert len(tok) == m.config.vocab_size
    return batch, m


def test_stage1_loss_finite_and_only_vlm_has_grad(batch_and_model):
    batch, m = batch_and_model
    M.set_trainable(m, 1); m.zero_grad()
    out = m(**batch, stage=1)
    assert torch.isfinite(out["loss"]) and out["flow_loss"] is None
    out["loss"].backward()
    assert any(p.grad is not None for p in m.vlm.parameters())
    assert all(p.grad is None for p in m.expert.parameters())


def test_stage2_loss_finite_and_vlm_frozen(batch_and_model):
    batch, m = batch_and_model
    M.set_trainable(m, 2); m.zero_grad()
    out = m(**batch, stage=2)
    assert torch.isfinite(out["loss"]) and out["vlm_loss"] is None
    out["loss"].backward()
    assert all(p.grad is None for p in m.vlm.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.expert.parameters())
```

- [ ] **Step 2: Run it to verify it fails**

Run: `CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_model_smoke.py -q`
Expected: FAIL, `ImportError: cannot import name 'model'`

- [ ] **Step 3: Write model.py**

```python
"""FeintVLA: Cosmos-Reason2 VLM + Alpamayo 1.5 flow-matching expert, with the two-stage training forward."""
from __future__ import annotations

import einops
import torch
from alpamayo1_5.config import Alpamayo1_5Config
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

from .action_space import N_STEPS
from .paths import BACKBONE

PIXELS = 256 * 256


def make_config(backbone=BACKBONE, attn="flash_attention_2", expert_hidden=1024, expert_intermediate=2816):
    return Alpamayo1_5Config(
        vlm_name_or_path=str(backbone), vlm_backend="qwenvl3", traj_vocab_size=256,
        tokens_per_history_traj=0, tokens_per_future_traj=2 * N_STEPS,
        min_pixels=PIXELS, max_pixels=PIXELS, add_special_tokens=True,
        traj_tokenizer_cfg=None, hist_traj_tokenizer_cfg=None,
        model_dtype="bfloat16", attn_implementation=attn,
        action_space_cfg={"_target_": "feint_cr2.action_space.FeintVelocityActionSpace"},
        diffusion_cfg={"_target_": "alpamayo1_5.diffusion.flow_matching.FlowMatching", "int_method": "euler", "x_dims": None},
        action_in_proj_cfg={"_target_": "alpamayo1_5.models.action_in_proj.PerWaypointActionInProjV2",
                            "hidden_size": 512, "max_freq": 100.0, "num_enc_layers": 2, "num_fourier_feats": 20},
        action_out_proj_cfg={"_target_": "torch.nn.Linear"},
        expert_cfg={"hidden_size": expert_hidden, "intermediate_size": expert_intermediate},
        keep_same_dtype=True, expert_non_causal_attention=True,
    )


class FeintVLA(Alpamayo1_5):
    def fuse_traj_tokens(self, input_ids, traj_data=None):
        return input_ids                       # no history tokens; future tokens are literal <i..> in the text

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw, labels=None, action_chunk=None,
                stage=1, stop_grad_from_vlm=True, **_):
        vlm_kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
                          image_grid_thw=image_grid_thw, use_cache=stage == 2)
        if stage == 1:
            out = self.vlm(labels=labels, **vlm_kwargs)
            return {"loss": out.loss, "vlm_loss": out.loss, "flow_loss": None}
        with torch.no_grad():
            vlm_out = self.vlm(**vlm_kwargs)
        start_id = self.config.traj_token_ids["future_start"]
        last_start = (input_ids == start_id).nonzero(as_tuple=False)[-1, 1] + 1
        action = action_chunk.to(self.expert.dtype).reshape(-1, *self.action_space.get_action_space_dims())
        td = self.diffusion.construct_training_data(action)
        embeds = self.action_in_proj(td["noisy_x"], td["timesteps"])
        kv = vlm_out.past_key_values
        kv.crop(int(last_start))
        if stop_grad_from_vlm:
            for layer in kv.layers:
                layer.keys, layer.values = layer.keys.detach(), layer.values.detach()
        n = embeds.shape[1]
        pos = einops.repeat(torch.arange(n, device=embeds.device), "l -> 3 b l", b=input_ids.shape[0]).clone()
        pos += (vlm_out.rope_deltas + kv.get_seq_length()).to(pos.device)
        kw = {"is_causal": False} if self.config.expert_non_causal_attention else {}
        ex = self.expert(inputs_embeds=embeds, position_ids=pos, past_key_values=kv, attention_mask=None, use_cache=True, **kw)
        pred = self.action_out_proj(ex.last_hidden_state[:, -n:]).view(-1, *self.action_space.get_action_space_dims())
        loss = self.diffusion.compute_loss_from_pred(training_data=td, pred=pred)
        return {"loss": loss, "vlm_loss": None, "flow_loss": loss}


def set_trainable(model, stage):
    for p in model.vlm.parameters():
        p.requires_grad = stage == 1
    for mod in (model.expert, model.action_in_proj, model.action_out_proj):
        for p in mod.parameters():
            p.requires_grad = stage == 2


def load_model(backbone_or_checkpoint, attn="flash_attention_2", device="cuda"):
    path = str(backbone_or_checkpoint)
    if (torch.cuda.is_available() and path.endswith("Cosmos-Reason2-2B")) or path.startswith("nvidia/"):
        model = FeintVLA.from_pretrained_submodules(make_config(path, attn=attn))
    else:
        model = FeintVLA.from_pretrained(path, attn_implementation=attn)
    return model.to(device)
```

Note for the implementer: `Alpamayo1_5.__init__` reads `self.vlm.config.text_config` to build the expert, so `from_pretrained_submodules` must have loaded the VLM first; this is what the base class does. If `kv.layers` does not exist in transformers 4.57.1's `DynamicCache`, use `kv.key_cache[i] = kv.key_cache[i].detach()` / `value_cache` instead; verify against the recipe file `sft_alpamayo_r1.py` which uses `kv_cache.layers` with that exact version.

- [ ] **Step 4: Run the smoke test**

Run: `CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_model_smoke.py -q`
Expected: `2 passed` (about 1 minute: loads the 2B backbone once).

- [ ] **Step 5: Commit**

```bash
git add VLA/feint_cr2/model.py VLA/tests/test_cr2_model_smoke.py
git commit -m "feint_cr2: FeintVLA model with stage-1/2 training forward"
```

---

### Task 6: Training script and smoke runs

**Files:**
- Create: `VLA/feint_cr2/train.py`

**Interfaces:**
- CLI: `python -m feint_cr2.train --stage 1 --data VLA/cr2_data/train_credited --val VLA/cr2_data/val_all --out VLA/outputs/cr2_stage1_credited [--init <backbone|checkpoint>] [--epochs 3] [--lr 2e-5] [--bs 8] [--accum 4] [--max-steps N] [--max-examples N] [--attn sdpa] [--save-steps 500]`; stage 2 the same with `--stage 2 --init VLA/outputs/cr2_stage1_credited/final`.
- Produces: HF `Trainer` checkpoints `checkpoint-<step>/` and `final/` saved with `model.save_pretrained` (so `FeintVLA.from_pretrained` reloads them) plus the tokenizer; `trainer_state.json` with train/eval loss; stage 1 also logs `eval_action_token_acc` and `eval_decision_acc` from a `compute_metrics` that argmaxes the logits on the supervised positions (action-token accuracy over the 16 `<i..>` positions; decision accuracy = exact match of the token span after `Decision:` up to the newline).

- [ ] **Step 1: Write train.py**

```python
"""Two-stage training. Stage 1: VLM SFT (reasoning + action tokens). Stage 2: frozen VLM, flow-matching expert."""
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
    """Trainer calls model(**batch) and reads .loss; route the stage."""
    def __init__(self, model, stage):
        super().__init__(); self.model, self.stage = model, stage
        self.config = model.config
    def forward(self, **batch):
        out = self.model(**batch, stage=self.stage)
        if self.stage == 1:
            return {"loss": out["loss"], "logits": None}
        return {"loss": out["loss"]}
    def save_pretrained(self, path, **kw):
        self.model.save_pretrained(path, **kw)


def _token_metrics(tok, i0, eval_pred):
    """Only used in stage 1 with preserve logits off: Trainer passes (predictions, labels)."""
    preds, labels = eval_pred
    sup = labels != D.IGNORE
    acc = (preds == labels)[sup].mean() if sup.any() else 0.0
    is_act = (labels >= i0) & (labels < i0 + 256)
    act_acc = (preds == labels)[is_act].mean() if is_act.any() else 0.0
    return {"token_acc": float(acc), "action_token_acc": float(act_acc)}


def _preprocess_logits(logits, labels):
    return logits.argmax(-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--val", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=str(BACKBONE)); ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=-1); ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--save-steps", type=int, default=500); ap.add_argument("--eval-examples", type=int, default=512)
    a = ap.parse_args(argv)
    lr = a.lr or (2e-5 if a.stage == 1 else 1e-4)

    processor, tok = D.load_processor(a.init if Path(a.init).exists() else BACKBONE)
    model = load_model(a.init, attn=a.attn, device="cuda")
    set_trainable(model, a.stage)
    if a.stage == 1:
        model.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train_ds = D.CachedDataset(a.data)
    if a.max_examples:
        train_ds.items = train_ds.items[: a.max_examples]
    val_ds = None
    if a.val:
        val_ds = D.CachedDataset(a.val); val_ds.items = val_ds.items[:: max(1, len(val_ds) // a.eval_examples)][: a.eval_examples]
    collate = partial(D.collate, pad_id=tok.pad_token_id)
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs,
        gradient_accumulation_steps=a.accum, learning_rate=lr, lr_scheduler_type="cosine", warmup_steps=100,
        num_train_epochs=a.epochs, max_steps=a.max_steps, bf16=True, logging_steps=10,
        eval_strategy="steps" if val_ds else "no", eval_steps=a.save_steps, save_steps=a.save_steps, save_total_limit=3,
        dataloader_num_workers=4, remove_unused_columns=False, report_to="none", seed=1000,
        label_names=["labels"], prediction_loss_only=a.stage == 2,
    )
    i0 = tok.convert_tokens_to_ids("<i0>")
    trainer = Trainer(model=_Wrapped(model, a.stage), args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate,
                      compute_metrics=partial(_token_metrics, tok, i0) if a.stage == 1 else None,
                      preprocess_logits_for_metrics=_preprocess_logits if a.stage == 1 else None)
    trainer.train()
    final = Path(a.out) / "final"
    model.save_pretrained(final); tok.save_pretrained(final); processor.save_pretrained(final)
    json.dump({"stage": a.stage, "init": a.init, "data": a.data, "lr": lr, "steps": trainer.state.global_step},
              open(final / "feint_cr2_run.json", "w"))
    print(f"saved {final}")


if __name__ == "__main__":
    main()
```

Implementer notes: in stage 1 the wrapped forward must return logits for `compute_metrics`; change `return {"loss": ..., "logits": None}` to run `self.model.vlm(...)` directly and return `{"loss": out.loss, "logits": out.logits}` (the `FeintVLA.forward` stage-1 branch should return `out.logits` as well; add a `"logits"` key there). Memory: logits for batch 8 x ~500 tokens x 155k vocab in bf16 is about 1.2 GB, fine on an H200.

- [ ] **Step 2: Smoke runs (stage 1 then stage 2, 20 steps each on 64 examples)**

```bash
PY=~/miniconda3/envs/cosmos/bin/python
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_cr2.train --stage 1 --data VLA/cr2_data/train_credited --val VLA/cr2_data/val_all \
  --out VLA/outputs/cr2_smoke_s1 --max-steps 20 --max-examples 64 --bs 4 --accum 1 --save-steps 20 --eval-examples 16
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_cr2.train --stage 2 --data VLA/cr2_data/train_credited --val VLA/cr2_data/val_all \
  --init VLA/outputs/cr2_smoke_s1/final --out VLA/outputs/cr2_smoke_s2 --max-steps 20 --max-examples 64 --bs 4 --accum 1 --save-steps 20 --eval-examples 16
ls VLA/outputs/cr2_smoke_s2/final
```
Expected: both runs print decreasing loss and `saved .../final`; `final/` holds `config.json`, `model.safetensors` (or shards), tokenizer files. If flash-attn fails to import, rerun with `--attn sdpa`.

- [ ] **Step 3: Commit**

```bash
git add VLA/feint_cr2/train.py
git commit -m "feint_cr2: two-stage trainer"
```

---

### Task 7: Policy adapter, language metrics, smoke evaluation

**Files:**
- Create: `VLA/feint_cr2/policy.py`, `VLA/feint_cr2/metrics.py`, `VLA/tests/test_cr2_policy.py`

**Interfaces:**
- `policy.FeintCR2Policy(model, processor, tokenizer, device, n_action_steps=2, temperature=0.6, top_p=0.98)`: `reset()`, `act(obs) -> np.ndarray[2]`, attributes `nan_count`, `no_marker_count`, `last_reasoning: str`. `act` builds `messages(PIL image from obs["image"], obs["instruction"], obs["state"])`, tokenizes with `add_generation_prompt=True`, calls `model.sample_trajectories_from_data_with_vlm_rollout(data, num_traj_samples=1, num_traj_sets=1, temperature, top_p, return_extra=True, max_generation_length=96)` with dummy `ego_history_xyz = zeros(B,1,1,3)`, `ego_history_rot = eye(3)[None,None,None]`, takes `pred_xyz[0,0,0,:,:2]` as the (8,2) chunk, clips each step to the unit disc, queues `n_action_steps` actions. `load_policy(checkpoint_dir, device="cuda", n_action_steps=2, attn="flash_attention_2") -> FeintCR2Policy`.
- `metrics.run(checkpoint_dir, val_cache_dir, n=1000, out_json)`: greedy generation (`temperature=0`, i.e. `do_sample=False` via `top_p=1.0, temperature=1e-6` or by calling `model.vlm.generate` directly with `ExpertLogitsProcessor`) of the assistant turn for `n` evenly spaced val examples; parse with `coc.parse_coc`; report `decision_acc`, `side_acc` (when the label has a side), `defender_committed_acc` vs `tom.def_committed_side`, `defender_oracle_acc` vs sign of `oracle.def_belief` when `|belief| > 0.4`, `deceived_acc`, `lag_mae`, `consistency` (for predicted `CUT/JAB <side>`: sign of the mean `cx` of the expert chunk agrees with `<side>`), `action_mae` (expert chunk vs `action_chunk`). Writes JSON and prints a table. The val cache must therefore also keep `tom`, `oracle` and `reasoning` in `meta` (extend `encode_example` meta with `tom`, `oracle`, `mode`, `sequence` in Task 4 if not already there, and rebuild the val cache).
- Reuses `feint_pi05.evaluate.run` and `feint_pi05.report`.

- [ ] **Step 1: Write the failing policy test (fake model, no GPU)**

`VLA/tests/test_cr2_policy.py`:
```python
import numpy as np, torch
from feint_cr2 import policy as P


class FakeModel:
    def __init__(self, chunk, text="Decision: CUT right\nDefender: left, deceived, lag ~2, ENGAGE, cut safe\nBecause: x"):
        self.chunk, self.text, self.calls = chunk, text, 0
    def sample_trajectories_from_data_with_vlm_rollout(self, data, **kw):
        self.calls += 1
        xyz = torch.tensor(self.chunk, dtype=torch.float32)[None, None, None]       # (B=1, ns=1, nj=1, 8, 3)
        return xyz, None, {"text": np.array([[[self.text]]])}


class FakeProc:
    def apply_chat_template(self, msgs, **kw):
        return "prompt"
    def __call__(self, text, images, return_tensors):
        return {"input_ids": torch.zeros(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long),
                "pixel_values": torch.zeros(1, 3), "image_grid_thw": torch.tensor([[1, 1, 1]])}


def _obs():
    return {"image": np.zeros((256, 256, 3), np.uint8), "instruction": "go", "state": [0.5, 0.1, 1.57, 0, 0]}


def test_act_queues_and_clips():
    chunk = [[3.0, 4.0, 0.0]] * 4 + [[0.1, -0.2, 0.0]] * 4
    fm = FakeModel(chunk)
    pol = P.FeintCR2Policy(fm, FakeProc(), None, device="cpu", n_action_steps=2)
    a1, a2, a3 = pol.act(_obs()), pol.act(_obs()), pol.act(_obs())
    assert np.allclose(a1, [0.6, 0.8]) and np.allclose(a2, [0.6, 0.8]) and fm.calls == 1
    assert fm.calls == 2 and np.allclose(a3, [0.6, 0.8])
    assert pol.last_reasoning.startswith("Decision: CUT right")


def test_nan_replaced_and_counted():
    pol = P.FeintCR2Policy(FakeModel([[float("nan"), 0.0, 0.0]] * 8), FakeProc(), None, device="cpu", n_action_steps=1)
    assert np.allclose(pol.act(_obs()), [0, 0]) and pol.nan_count == 1
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=VLA ~/miniconda3/envs/cosmos/bin/python -m pytest VLA/tests/test_cr2_policy.py -q`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Write policy.py**

```python
"""Stage-2 checkpoint -> act(obs) for feint_sim.vla_env.FeintEnv (VLM reasoning, then expert chunk)."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import data as D
from .action_space import N_STEPS


def clip_unit(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(a))
    return a / n if n > 1.0 else a


class FeintCR2Policy:
    def __init__(self, model, processor, tokenizer, device="cuda", n_action_steps=2, temperature=0.6, top_p=0.98):
        self.model, self.proc, self.tok, self.device = model, processor, tokenizer, device
        self.n_action_steps, self.temperature, self.top_p = n_action_steps, temperature, top_p
        self.queue, self.nan_count, self.no_marker_count, self.last_reasoning = deque(), 0, 0, ""

    def reset(self):
        self.queue.clear()

    @torch.no_grad()
    def _query(self, obs):
        image = Image.fromarray(np.ascontiguousarray(obs["image"]))
        msgs = D.messages(image, obs["instruction"], obs["state"])
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        tok = self.proc(text=[text], images=[image], return_tensors="pt")
        tok = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in tok.items()}
        data = {"ego_history_xyz": torch.zeros(1, 1, 1, 3, device=self.device),
                "ego_history_rot": torch.eye(3, device=self.device)[None, None, None], "tokenized_data": tok}
        xyz, _rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
            data, num_traj_samples=1, num_traj_sets=1, temperature=self.temperature, top_p=self.top_p,
            return_extra=True, max_generation_length=96)
        self.last_reasoning = str(np.asarray(extra["text"]).reshape(-1)[0]) if "text" in extra else ""
        chunk = xyz[0, 0, 0, :, :2].float().cpu().numpy() if xyz.dim() == 5 else xyz.reshape(N_STEPS, -1)[:, :2].float().cpu().numpy()
        if not np.all(np.isfinite(chunk)):
            self.nan_count += 1
            chunk = np.nan_to_num(chunk)
        return [clip_unit(c) for c in chunk]

    def act(self, obs):
        if not self.queue:
            self.queue.extend(self._query(obs)[: self.n_action_steps])
        return self.queue.popleft()


def load_policy(checkpoint_dir, device="cuda", n_action_steps=2, attn="flash_attention_2", **kw):
    from .model import FeintVLA
    d = str(Path(checkpoint_dir))
    model = FeintVLA.from_pretrained(d, attn_implementation=attn).to(device).eval()
    processor, tok = D.load_processor(d)
    return FeintCR2Policy(model, processor, tok, device=device, n_action_steps=n_action_steps, **kw)
```

- [ ] **Step 4: Write metrics.py**

```python
"""Language metrics of a stage-1 or stage-2 checkpoint on cached val examples.

python -m feint_cr2.metrics --checkpoint VLA/outputs/cr2_stage2_credited/final --val VLA/cr2_data/val_all --n 1000 --out VLA/outputs/cr2_stage2_credited/metrics_val.json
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
from .coc import SIDE, decision_side, parse_coc
from .model import FeintVLA


@torch.no_grad()
def generate_reasoning(model, tok, batch, device, max_new=96):
    """Greedy reasoning text for a collated batch whose input_ids end at the assistant prompt."""
    eos = tok.convert_tokens_to_ids(SPECIAL_TOKENS["traj_future_start"])
    out = model.vlm.generate(
        input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device),
        pixel_values=batch["pixel_values"].to(device), image_grid_thw=batch["image_grid_thw"].to(device),
        do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
        stopping_criteria=StoppingCriteriaList([StopAfterEOS(eos_token_id=eos)]),
        logits_processor=LogitsProcessorList([ExpertLogitsProcessor(model.config.traj_token_start_idx, model.config.traj_vocab_size)]))
    gen = out[:, batch["input_ids"].shape[1]:]
    texts = tok.batch_decode(gen, skip_special_tokens=False)
    return [t.split(SPECIAL_TOKENS["cot_start"])[-1].split(SPECIAL_TOKENS["cot_end"])[0].strip() for t in texts]


def prompt_only(example, tok):
    """Cut a cached example back to the prompt (everything before the first supervised token)."""
    n = int((example["labels"] != D.IGNORE).nonzero()[0])
    e = dict(example); e["input_ids"] = example["input_ids"][:n]; e["labels"] = example["labels"][:n]
    return e


def score(pred_texts, examples):
    rows = []
    for text, ex in zip(pred_texts, examples):
        p, m = parse_coc(text), ex["meta"]
        side_true = m.get("side"); tom, oracle = m["tom"], m["oracle"]
        rows.append({
            "decision": p["decision"] == m["mode"],
            "side": (p["side"] == side_true) if side_true else None,
            "committed": p["defender"]["committed"] == SIDE[tom["def_committed_side"]],
            "oracle": ((p["defender"]["committed"] == ("right" if oracle["def_belief"] > 0 else "left")) if abs(oracle["def_belief"]) > 0.4 else None),
            "deceived": p["defender"]["deceived"] == bool(tom["def_deceived"]),
            "lag_err": abs(p["defender"]["lag"] - int(tom["tau_hat"])) if p["defender"]["lag"] is not None else None,
        })
    def mean(k):
        v = [r[k] for r in rows if r[k] is not None]
        return float(np.mean(v)) if v else None
    return {"n": len(rows), "decision_acc": mean("decision"), "side_acc": mean("side"), "defender_committed_acc": mean("committed"),
            "defender_oracle_acc": mean("oracle"), "deceived_acc": mean("deceived"), "lag_mae": mean("lag_err")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--attn", default="flash_attention_2"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = "cuda"
    model = FeintVLA.from_pretrained(a.checkpoint, attn_implementation=a.attn).to(device).eval()
    _, tok = D.load_processor(a.checkpoint)
    ds = D.CachedDataset(a.val); items = ds.items[:: max(1, len(ds) // a.n)][: a.n]
    texts = []
    for i in range(0, len(items), a.bs):
        batch = D.collate([prompt_only(e, tok) for e in items[i:i + a.bs]], tok.pad_token_id)
        texts += generate_reasoning(model, tok, batch, device)
    res = score(texts, items); res["examples"] = [{"pred": t, "true_mode": e["meta"]["mode"]} for t, e in list(zip(texts, items))[:20]]
    json.dump(res, open(a.out, "w"), indent=1)
    print({k: v for k, v in res.items() if k != "examples"})


if __name__ == "__main__":
    main()
```

Task 4 follow-up required by this file: `encode_example` meta must include `"tom": sample["tom"]`, `"oracle": sample["oracle"]`, `"side": decision_side(sample)`, `"sequence": sample["episode"]["sequence"]`. Add them in Task 4 before building the caches (the test in Task 4 does not check them, so add an assertion `assert "tom" in e["meta"]` there too).

- [ ] **Step 5: Run the policy test, then a 3-episode smoke evaluation and a 32-example metrics run on the smoke checkpoint**

```bash
PY=~/miniconda3/envs/cosmos/bin/python
PYTHONPATH=VLA $PY -m pytest VLA/tests/test_cr2_policy.py -q
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY - <<'EOF'
from feint_cr2.policy import load_policy
from feint_pi05.evaluate import run, write_jsonl
p = load_policy("VLA/outputs/cr2_smoke_s2/final", n_action_steps=2)
rows = run(p.act, "test_id", 3, label="cr2_smoke", reset_fn=p.reset)
print(rows, "nan", p.nan_count, "no_marker", p.no_marker_count, "last reasoning:", p.last_reasoning[:200])
EOF
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_cr2.metrics --checkpoint VLA/outputs/cr2_smoke_s1/final --val VLA/cr2_data/val_all --n 32 --out VLA/outputs/cr2_smoke_s1/metrics_val.json
```
Expected: `2 passed`; three episode rows with outcomes and a printed reasoning string; a metrics dict with finite numbers (accuracy near chance for a 20-step model is fine). Measure the wall time of the 3 episodes and write it into `VLA/README.md` (expected 1 to 2 minutes per episode).

- [ ] **Step 6: Commit**

```bash
git add VLA/feint_cr2/policy.py VLA/feint_cr2/metrics.py VLA/tests/test_cr2_policy.py VLA/feint_cr2/data.py
git commit -m "feint_cr2: policy adapter for FeintEnv and language metrics"
```

---

### Task 8: Full runs, evaluation, report

**Files:**
- Modify: `VLA/README.md` (results section)

- [ ] **Step 1: Stage 1 on credited (GPU 0), ~4,700 steps**

```bash
PY=~/miniconda3/envs/cosmos/bin/python
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA nohup $PY -m feint_cr2.train --stage 1 --data VLA/cr2_data/train_credited --val VLA/cr2_data/val_all \
  --out VLA/outputs/cr2_stage1_credited --epochs 3 --bs 8 --accum 4 --save-steps 500 > VLA/outputs/cr2_stage1_credited.log 2>&1 &
```
Expected: eval loss decreasing; `eval_action_token_acc` rising; at the end `final/`. Then metrics on val: `PYTHONPATH=VLA $PY -m feint_cr2.metrics --checkpoint VLA/outputs/cr2_stage1_credited/final --val VLA/cr2_data/val_all --n 1000 --out VLA/outputs/cr2_stage1_credited/metrics_val.json`. Decision accuracy below 0.9 means the prompt/mask is wrong: stop and inspect `examples` in the JSON.

- [ ] **Step 2: Stage 2 on credited (GPU 0 after stage 1, or GPU 1)**

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=VLA nohup $PY -m feint_cr2.train --stage 2 --data VLA/cr2_data/train_credited --val VLA/cr2_data/val_all \
  --init VLA/outputs/cr2_stage1_credited/final --out VLA/outputs/cr2_stage2_credited --epochs 3 --bs 16 --accum 4 --save-steps 500 > VLA/outputs/cr2_stage2_credited.log 2>&1 &
```

- [ ] **Step 3: Closed-loop evaluation**

Intermediate checkpoints: 140 setups (`--start 0 --n 140` is a contiguous block; use every 4th index instead by passing `--n 560` only for the final). Final checkpoint: all 560 `test_id` and 240 `test_ood`:
```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=VLA $PY - <<'EOF'
import sys
from feint_cr2.policy import load_policy
from feint_pi05.evaluate import run, write_jsonl
p = load_policy("VLA/outputs/cr2_stage2_credited/final", n_action_steps=2)
for split, n in (("test_id", 560), ("test_ood", 240)):
    rows = run(p.act, split, n, label="cr2_credited:k2", reset_fn=p.reset)
    for r in rows: r["checkpoint"] = "cr2_stage2_credited/final"; r["n_action_steps"] = 2
    write_jsonl(rows, f"VLA/outputs/cr2_stage2_credited/eval_{split}_final.jsonl")
    print(split, "nan", p.nan_count, "no_marker", p.no_marker_count)
EOF
PYTHONPATH=VLA ~/miniconda3/envs/lerobot/bin/python -m feint_pi05.report VLA/outputs/reference/honest_test_id.jsonl VLA/outputs/pi05_credited/eval_test_id_012000.jsonl VLA/outputs/cr2_stage2_credited/eval_test_id_final.jsonl --out VLA/outputs/report_cr2_test_id.md
```
Expected: a table with honest 0.089, pi0.5 credited 12k 0.448, and the CR2 row; by-tau and by-rho breakdowns.

- [ ] **Step 4: Metrics on the stage-2 checkpoint, consistency, README**

Run `feint_cr2.metrics` on `cr2_stage2_credited/final` (the VLM is unchanged from stage 1, so the language numbers repeat; the file documents that). Add to `VLA/README.md` under `## Results`: the closed-loop table, the language metrics table (decision_acc, side_acc, defender_committed_acc, defender_oracle_acc, deceived_acc, lag_mae), the per-episode latency, and the exact commands. Commit:
```bash
git add VLA/README.md
git commit -m "feint_cr2: first Cosmos-Reason2 reasoning VLA results"
```
