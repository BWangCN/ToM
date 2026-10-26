# Feint-Sim VLA: fine-tuning pi0.5 on the feint dataset

Date: 2026-10-25. Status: approved design, pending implementation plan.

## Goal

Fine-tune the pi0.5 vision-language-action model (LeRobot port, `lerobot/pi05_base`) on the
`feint-sim-vla-v1.6.0-2026-10-24` dataset so that it drives the blue attacker past the scripted defender,
and measure its closed-loop win rate against the dataset's reference numbers (honest sprint 0.089,
rule-based expert 0.311 on the 560 `test_id` setups).

This is the first of two tracks. The second track (Qwen2.5-VL-3B LoRA for language reasoning) is out of
scope here and gets its own spec. No separate learned control group (SmolVLA etc.) is built; the honest
sprint and the expert are the lower and upper reference.

## Non-goals

- No language output from the policy. pi0.5 consumes the instruction and emits actions only.
- No changes to existing repo code (`sim2d/`, `IsaacToM/`, `tom/`). Everything new lives in `VLA/`.
- No multi-node training. One GPU per run; the three H200s run independent configurations.
- No modification of the dataset release itself.

## Inputs and constraints

- Dataset archive: `/home/mkim229/ToM/feint-sim-vla-v1.6.0-2026-10-24.tar.gz` (904 MB). Extracted copy
  lives under `data/feint-sim-vla-v1.6.0-2026-10-24/` (git-ignored). Per step: 256x256 PNG, instruction,
  `action` [cx, cy] with |a| <= 1, `state` [x, y, theta, v, omega], episode labels (`outcome`, `credit`,
  `attacker_lag`, defender type). 10 Hz.
- Simulator: `code/feint-sim-1.6.0-ea7ee99.zip` inside the archive; `feint_sim.vla_env.FeintEnv`
  (numpy, pillow, pyyaml, tqdm, matplotlib) gives `reset(index)` / `step([cx, cy])` with observations
  `image` (HxWx3 uint8), `instruction`, `state`, `t`, `done`, `info.outcome`.
- Hardware: 3x NVIDIA H200 NVL (143 GB each). Disk: ~259 GB free.
- Python: existing `env_isaaclab` (torch 2.7) is not touched. A dedicated conda env `lerobot`
  (Python 3.10, `pip install 'lerobot[pi]'`, plus `feint_sim` installed from the archive zip) is created.
- Hugging Face: token present. The PaliGemma tokenizer `google/paligemma-3b-pt-224` is gated; its license
  must be accepted on the Hub once (user action if not already done).
- Shared repo rule: new package only; commit only our own files.

## Architecture

```
archive -> extract -> VLA/feint_pi05/convert.py -> LeRobotDataset (local, HF_LEROBOT_HOME)
                                                           |
                                        VLA/feint_pi05/train.sh (lerobot-train, pi05)
                                                           |
                                              outputs/<job>/checkpoints/...
                                                           |
          FeintEnv  <-- VLA/feint_pi05/evaluate.py (policy wrapper) --> results jsonl + summary
```

Package layout:

```
VLA/
  feint_pi05/
    __init__.py
    paths.py        # dataset root, LeRobot home, outputs; env-var overrides
    convert.py      # dataset -> LeRobotDataset
    policy.py       # LeRobot pi05 checkpoint -> callable(obs) -> [cx, cy]
    evaluate.py     # closed-loop evaluation on a split
    report.py       # summary table (overall, per tau / rho / lag), reference rows
    train.sh        # pinned lerobot-train command(s)
    setup_env.sh    # creates the conda env, installs lerobot[pi] and feint_sim
  tests/
    test_convert.py
    test_policy_adapter.py
    test_evaluate.py
  README.md
```

## Components

### convert.py

Input: extracted dataset root, split name, filter (`all`, `credited`, `credited_lag0`, `feint`
= all non-honest-control episodes), output repo id (local, e.g. `feint/pi05_train_credited`).

Reads `samples/<split>.jsonl.gz` (one line per step, already carries everything) and the frame PNGs it
points to. Builds a LeRobotDataset with `LeRobotDataset.create(...)`, `add_frame`, `save_episode`:

| key | shape / dtype | source |
|---|---|---|
| `observation.images.top` | 256x256x3 uint8, video | `image` PNG |
| `observation.state` | float32 [5] | `state` |
| `action` | float32 [2] | `action` |
| task | string | `instruction` |

fps = 10. One LeRobot episode per dataset episode, in file order. The 8-step `action_chunk` is not
stored; LeRobot builds chunks from consecutive `action` rows with `delta_timestamps`.

Alongside the dataset, writes `episodes_meta.jsonl` (episode index, dataset `episode_id`, outcome,
credit, cf_outcome, honest_control, attacker_lag, lag_bucket, defender type, length) so results can be
sliced later.

Filters select episodes, never individual steps: `credited` keeps episodes with `episode.credit == true`;
`credited_lag0` additionally requires `attacker_lag == 0`. Expected sizes (train): all 3800 ep /
132,186 steps; credited 1,035 ep / ~35k steps; credited_lag0 ~ 25k steps.

Statistics: `meta/stats.json` is produced by LeRobot at save time (mean/std/min/max). Training uses
MEAN_STD normalization, so quantile stats are not required.

### train.sh

A shell script with the pinned command, parameterized by dataset repo id, job name and GPU index:

```
CUDA_VISIBLE_DEVICES=$GPU lerobot-train \
  --dataset.repo_id=$REPO --dataset.root=$HF_LEROBOT_HOME/$REPO \
  --policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base \
  --policy.normalization_mapping='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"IDENTITY"}' \
  --policy.chunk_size=10 --policy.n_action_steps=10 --policy.empty_cameras=2 \
  --policy.freeze_vision_encoder=false --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=32 --steps=20000 --save_freq=2000 --num_workers=8 --seed=1000 \
  --output_dir=VLA/outputs/$JOB --job_name=$JOB
```

- `chunk_size=10` (1.0 s at 10 Hz) instead of the default 50: feints are sub-second maneuvers and the
  dataset's own chunk is 8. `n_action_steps` at train time only sets the stored default; evaluation
  overrides it.
- `empty_cameras=2`: pi05_base has three image slots; we feed one camera.
- Relative actions stay off: `action` is an absolute desired velocity in the arena frame.
- Planned first runs (one per GPU): `credited` full fine-tune; `all` full fine-tune; `credited` with
  `train_expert_only=true` as a cheap ablation. Steps and batch size are starting points; a 20-step
  smoke run comes first.

### policy.py

`load_policy(checkpoint_dir, device, n_action_steps)` returns a callable `act(obs) -> np.ndarray[2]`.
Internally: load the LeRobot policy and its pre/post-processors from the checkpoint; convert
`obs["image"]` (HxWx3 uint8) to a 1x3xHxW float tensor in [0, 1] under key `observation.images.top`,
`obs["state"]` to a 1x5 float tensor under `observation.state`, `obs["instruction"]` as `task`;
call `select_action`; take the first two dims; clip to the unit disc (|a| <= 1). `reset()` clears the
policy's action queue at episode start. `n_action_steps` controls how many actions of a predicted chunk
are consumed before re-querying (1 = re-plan every step, default 2).

### evaluate.py

```
python -m feint_pi05.evaluate --checkpoint <dir> --split test_id --n 560 --n-action-steps 2 \
       --out VLA/outputs/<job>/eval_test_id.jsonl
```

Runs `FeintEnv(split)` over episode indices `[start, start+n)`, writes one JSON line per episode
(index, outcome, length, defender type, true goal, n_action_steps, checkpoint). Also supports
`--policy honest` to reproduce the 0.089 reference and prove the harness.

### report.py

Reads one or more result jsonl files and prints a table: win rate overall and per tau, per rho, with
the reference rows (honest 0.089, expert 0.311 on test_id) included. Markdown output goes to
`VLA/outputs/<job>/report.md`.

## Data flow details and edge cases

- Episode termination comes from the env; the policy never sees `done` mid-step. Max 200 steps.
- Actions outside the unit disc are clipped, never rejected. NaN from the policy is replaced by [0, 0]
  and counted in the report.
- The dataset's images were rendered with `mark_true_goal=False`; FeintEnv uses the same renderer config,
  so train and eval images match. Resolution 256 in both; pi05 resizes to 224 internally.
- Frames are stored as video (default LeRobot encoder). Trails are 1-2 px dots; if the smoke-test visual
  check shows compression artefacts that remove them, convert with image (PNG) storage instead. This
  is the one known risk in the conversion step and is checked explicitly.
- The converter is idempotent: an existing output repo is refused unless `--overwrite`.

## Testing

- `test_convert.py`: convert a 3-episode subset of `val`; assert episode count, step count equal to
  the sum of `T`, `action` and `state` rows match the jsonl to 1e-4, task strings match, fps 10, and one
  decoded frame has the expected blue/orange pixels present (trail check).
- `test_policy_adapter.py`: a fake policy object with `select_action` returning a fixed 32-dim tensor
  verifies tensor shapes/keys sent in, the 2-dim output, clipping, and NaN handling.
- `test_evaluate.py`: `--policy honest` on 20 `test_id` episodes runs end to end and returns a win
  rate in [0, 0.3]; the result jsonl has 20 lines with the required fields.
- Smoke train: `--steps=20` on the credited dataset finishes and writes a checkpoint; evaluate that
  checkpoint on 5 episodes without error.

Tests run with the `lerobot` env python from the repo root: `pytest VLA/tests -q`.

## Success criteria

1. Conversion of train `credited`, `all`, and `val` completes with matching counts.
2. A full fine-tune run finishes and its checkpoint, evaluated on all 560 `test_id` episodes, reports a
   win rate above the honest sprint (0.089). Reaching the expert's 0.311 is the stretch target.
3. The same checkpoint evaluated on `test_ood` (240 episodes) is reported alongside.
4. A report.md with per-tau / per-rho win rates exists for every evaluated checkpoint.

## Open items resolved

- Filter for the first run: `credited`. `all` runs in parallel on a second GPU.
- Normalization: MEAN_STD (avoids the quantile recompute step).
- Re-query period at eval: default 2, swept over {1, 2, 5} on the best checkpoint.
