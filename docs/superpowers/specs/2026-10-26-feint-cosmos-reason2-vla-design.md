# Feint-Sim reasoning VLA: Cosmos-Reason2 backbone + Alpamayo-style action expert

Date: 2026-10-26. Status: approved design; implementation deferred by the user.

## Goal

Train a reasoning vision-language-action model on `feint-sim-vla-v1.6.0-2026-10-24` following the Alpamayo-R1
recipe (arXiv 2511.00088, NVIDIA Alpamayo 1.5 code): a VLM backbone that writes a short chain-of-causation
reasoning and discrete action tokens, plus a separate flow-matching action expert that conditions on the
VLM's KV cache and produces the continuous action chunk. Measure (1) closed-loop win rate in FeintEnv and
(2) reasoning quality and reasoning-action consistency, which the pi0.5 baseline cannot provide.

Reference numbers on `test_id` (560 setups): honest sprint 0.089, rule-based expert 0.311, pi0.5 full
fine-tune on `credited` 0.448 (spec `2026-10-25-feint-pi05-finetune-design.md`, best checkpoint 12k).

## Decisions already made

- Backbone: `nvidia/Cosmos-Reason2-2B` (Qwen3-VL-2B architecture, post-trained for physical reasoning;
  gated on the Hub with automatic approval, NVIDIA Open Model License). 8B is a later config change only.
- Recipe: Alpamayo 1.5 model code (`github.com/NVlabs/alpamayo1.5`, Apache-2.0) used as a library; the
  training forward pass is ported from `alpamayo-recipes/recipes/alpamayo1_5_sft/models/sft_alpamayo_r1.py`.
  Alpamayo 1.5's own weights are not used (driving-specific).
- Action space: the dataset's `[cx, cy]` desired-velocity chunk, 8 steps at 10 Hz, bounds [-1, 1]. FeintEnv
  consumes `[cx, cy]` directly. A unicycle (v, omega) action space is a follow-up, not in scope.
- Training data: `train` split, filter `credited` (1,035 episodes, 50,369 steps) by default; `all` as an
  option. The pi0.5 runs showed credited >> all.
- Stages: 1 (VLM SFT) and 2 (expert) only. RL post-training (GRPO with reasoning / consistency / trajectory
  rewards) is a separate spec.
- No changes to existing repo code. New package `VLA/feint_cr2/`. New conda env `cosmos`.

## Model

```
user turn:      [image 256x256] + instruction + "State: x y theta v omega"
assistant turn: <reasoning text (CoC format)> <traj_future_start> <i..> x 16 <traj_future_end>
                                                 |
expert (flow matching) attends to the VLM KV cache up to <traj_future_start>, denoises an (8, 2) chunk
```

- VLM: `Qwen3VLForConditionalGeneration` loaded from Cosmos-Reason2-2B through `ReasoningVLA`
  (`vlm_name_or_path = nvidia/Cosmos-Reason2-2B`, `vlm_backend = qwenvl3`). The tokenizer is extended with
  `traj_vocab_size = 256` discrete tokens `<i0>..<i255>` plus the Alpamayo trajectory marker tokens.
- Discrete action tokens: each of the 16 chunk values (8 steps x [cx, cy]) is linearly quantized from
  [-1, 1] to 256 bins (`DiscreteTrajectoryTokenizer` with `dims_min = [-1, -1]`, `dims_max = [1, 1]`,
  `num_bins = 256`). `tokens_per_future_traj = 16`, no history trajectory tokens (`tokens_per_history_traj =
  0`; the state goes in as text).
- Expert: `Alpamayo1_5` builds it from the VLM `text_config` with overrides `expert_cfg = {hidden_size: 1024,
  intermediate_size: 2816, num_hidden_layers: <same as VLM>}`; same heads and head dim so it can read the
  VLM KV cache. `expert_non_causal_attention = true`.
- Flow matching: `FlowMatching` from `alpamayo1_5.diffusion` with its default shifted-beta time sampling;
  `PerWaypointActionInProjV2` / linear out projection with `x_dims = (8, 2)`.
- Action space class `FeintVelocityActionSpace(ActionSpace)`: `get_action_space_dims() -> (8, 2)`;
  `traj_to_action` returns the stored chunk (the dataset already provides it; the xyz/rot arguments carry the
  chunk and are otherwise ignored); `action_to_traj` returns the chunk unchanged as "xyz" with zero rotation.
  `is_within_bounds` checks |a| <= 1 per step.

## Data adapter (`feint_cr2/data.py`)

Input: the extracted release (`samples/<split>.jsonl.gz` + PNG frames), split, filter (same `FILTERS` as
`feint_pi05.convert`: all / feint / credited / credited_lag0).

Per step it builds one chat example:

- image: `image` PNG (256x256), passed to the Qwen3-VL processor with `min_pixels = max_pixels = 256*256`
  so the vision token count is fixed.
- user text: `instruction` + `"\nState: x={x:.3f} y={y:.3f} theta={theta:.2f} v={v:.2f} omega={omega:.2f}"`.
- reasoning text, CoC format (three lines, built only from fields the expert itself had):
  - `Decision: <mode> <side>` from `mode` / `phase` and, for JAB / CUT, the side in `episode.sequence` at
    that step (e.g. `Decision: CUT right`, `Decision: HONEST`, `Decision: MISDIRECT toward decoy`).
  - `Defender: <belief side or none>, <deceived|not deceived>, lag ~<tau_hat>, <GUARD|ENGAGE>, cut
    <safe|unsafe>` from `tom.def_committed_side`, `tom.def_deceived`, `tom.tau_hat`, `tom.def_mode_hat`,
    `tom.cut_now_safe`.
  - `Because: <reasoning>` (the dataset's templated sentence).
- action tokens: the 16 quantized values of `action_chunk`, masked with `chunk_mask` (padded steps repeat the
  last action, as in the release).
- labels: only the assistant turn is supervised (reasoning tokens + marker + action tokens); the user turn
  and image tokens are `IGNORE_INDEX`.
- targets for the expert: the float `action_chunk` (8, 2).

The adapter also exposes `decode_action_tokens(ids) -> (8, 2)` and `parse_reasoning(text) -> {decision,
side, defender: {...}}` for the metrics, and a `to_env_obs_example(obs)` builder used at inference that
produces the same user turn from a FeintEnv observation.

Caching: tokenized examples (ids, label mask, pixel values) are precomputed once per (split, filter) into
`VLA/cr2_data/<split>_<filter>/` as sharded `.pt` files, because the Qwen3-VL image processor is slow.

## Training (`feint_cr2/train.py`)

One script, `--stage 1|2`, Hugging Face `Trainer`, bf16, gradient checkpointing, one GPU per run
(2B fits; 8B would need DeepSpeed ZeRO-2 and is not configured here).

- Stage 1: `cotrain_vlm = true`, expert not instantiated. Loss = VLM cross-entropy over the assistant turn.
  lr 2e-5 cosine with 100 warmup steps, effective batch 32 (per-device 8 x accumulation 4), 3 epochs over
  the credited set (about 4,700 steps), checkpoint every 500 steps, keep the last 3 plus the best by val
  loss. Output `VLA/outputs/cr2_stage1_<filter>/`.
- Stage 2: load the stage-1 VLM, freeze it (`cotrain_vlm = false`), detach the KV cache
  (`stop_grad_from_vlm = true`), train expert + projections with the conditional flow-matching loss. lr 1e-4,
  effective batch 64, 3 epochs, same checkpointing. Output `VLA/outputs/cr2_stage2_<filter>/`.
- Both stages log train/val loss; stage 1 additionally logs token accuracy on the action tokens and on the
  `Decision:` line, computed on val every 500 steps.

Disk: a 2B checkpoint is about 5 GB (bf16) + optimizer 10 GB; keep at most 3 per run (`save_total_limit`),
and reuse `VLA/feint_pi05/prune_checkpoints.sh` semantics only if needed. 145 GB free at the time of writing.

## Inference and evaluation

- `feint_cr2/policy.py`: `load_policy(stage2_dir, device, n_action_steps=2, temperature=0.6, top_p=0.98)`
  returns a `FeintPolicy`-compatible object (`act(obs) -> [cx, cy]`, `reset()`, `nan_count`), reusing the
  interface of `feint_pi05.policy`. `act` builds the user turn from the observation, runs
  `sample_trajectories_from_data_with_vlm_rollout` with `num_traj_samples = 1`, keeps the generated
  reasoning text (last one stored on `self.last_reasoning`), decodes the (8, 2) chunk, clips to the unit
  disc and serves the first `n_action_steps` actions before re-querying. Expected latency: VLM generation of
  about 60 reasoning tokens + 10 Euler steps of the expert, roughly 0.5 to 1 s per query on an H200; an
  episode of up to 200 steps at `n_action_steps = 2` is therefore 1 to 2 minutes, and a 560-episode
  evaluation runs in the background for several hours. A `--n` subset (e.g. 140 setups, every fourth index)
  is used for intermediate checkpoints; the final checkpoint gets all 560 plus `test_ood` 240.
- Closed loop: `feint_pi05.evaluate.run` is reused unchanged with this policy; results go to
  `VLA/outputs/cr2_stage2_<filter>/eval_<split>_<step>.jsonl` and `feint_pi05.report` makes the tables.
  The report gains one extra row set: pi0.5 credited 12k (0.448) from `VLA/outputs/pi05_credited/`.
- Language metrics (`feint_cr2/metrics.py`), computed on the `val` split from stage-1 generations (teacher
  forcing off, greedy):
  - decision accuracy: `Decision:` mode and side equal to the dataset's `mode` / sequence side;
  - defender-belief accuracy: `Defender:` committed side equal to `tom.def_committed_side`, and separately
    equal to `oracle.def_belief` sign when |belief| > 0.4 (the latter measures ToM against ground truth);
  - reasoning-action consistency: for `Decision: CUT/JAB <side>`, the sign of the mean lateral component of
    the decoded discrete chunk (stage 1) or of the expert chunk (stage 2) agrees with `<side>`; reported as
    the fraction of steps where they agree;
  - action token accuracy and mean absolute error of the decoded chunk against `action_chunk`.

## Package layout

```
VLA/feint_cr2/
  __init__.py
  paths.py          # dataset root, cache root, outputs, backbone id; env-var overrides
  coc.py            # reasoning text builder + parser (pure functions, no torch)
  action_space.py   # FeintVelocityActionSpace, quantize / dequantize helpers
  data.py           # chat example builder, tokenization, cache writer, torch Dataset, collate
  model.py          # FeintVLA(Alpamayo1_5) + TrainableFeintVLA (ported stage-1/2 forward)
  train.py          # --stage 1|2, HF Trainer
  policy.py         # checkpoint -> act(obs)
  metrics.py        # language metrics on val
  setup_env.sh      # conda env `cosmos`, pinned deps, alpamayo1_5 at a fixed commit, backbone download
VLA/tests/
  test_coc.py, test_action_space.py, test_cr2_data.py, test_cr2_model_smoke.py, test_cr2_policy.py
```

## Environment

- conda env `cosmos`, Python 3.12 (alpamayo1_5 requires >= 3.12 per its pyproject; verify at setup), torch
  2.8.0 cu128, transformers 4.57.1, flash-attn >= 2.8.3 (build from wheel; if it fails, run with
  `attn_implementation = sdpa`), accelerate, einops, hydra-core, pillow, pytest, plus `feint_sim` from the
  release zip (as in `VLA/setup_env.sh`).
- `alpamayo1_5` installed with `pip install git+https://github.com/NVlabs/alpamayo1.5@<commit>` where
  `<commit>` is the hash of the clone inspected on 2026-10-26 (recorded in `setup_env.sh`).
- Backbone downloaded once to `VLA/checkpoints/Cosmos-Reason2-2B/` after the user accepts the gate.

## Error handling and edge cases

- Generation that never emits `<traj_future_start>`: the Alpamayo code falls back to the last position;
  the policy additionally counts it (`no_marker_count`) and still runs the expert.
- Non-finite or out-of-bounds chunk: clipped to the unit disc; NaN replaced by [0, 0] and counted.
- Episodes with `chunk_mask` zeros (end of episode): tokens come from the padded chunk exactly as stored.
- The gated backbone: `setup_env.sh` checks access first and prints the acceptance URL instead of failing
  deep inside the download.
- Tokenizer vocabulary growth: the VLM embedding and LM head are resized to the extended vocabulary before
  loading weights (handled by `ReasoningVLA`); the test suite asserts `len(tokenizer) == vocab_size`.

## Testing

- `test_coc.py`: builder produces the three lines for HONEST / JAB / CUT samples from `val`; parser inverts
  the builder on every val step (round trip), and tolerates a missing `Because:` line.
- `test_action_space.py`: quantize -> dequantize error <= 1/255 on random chunks; `is_within_bounds`.
- `test_cr2_data.py`: three val episodes -> examples; label mask covers only the assistant turn; exactly 16
  action tokens between the markers; the image token count is constant across examples; cache round trip.
- `test_cr2_model_smoke.py` (GPU, marked `slow`): a tiny Qwen3-VL config (2 layers, hidden 64) stands in for
  the backbone; stage-1 forward returns a finite loss; stage-2 forward with a frozen VLM returns a finite
  flow-matching loss and no VLM parameter receives a gradient.
- `test_cr2_policy.py`: a fake model object returning fixed reasoning text and a fixed chunk verifies the
  observation-to-prompt path, clipping, NaN handling and `n_action_steps` queueing.
- Smoke runs before the real ones: stage 1 for 20 steps on 50 examples, stage 2 for 20 steps on top of it,
  policy on 3 episodes.

## Success criteria

1. Stage 1 val action-token accuracy and decision accuracy are reported; decision accuracy >= 0.9 is
   expected given templated labels (lower means the prompt or masking is wrong).
2. Stage 2 checkpoint evaluated on all 560 `test_id` setups beats the honest sprint (0.089); matching or
   beating pi0.5 (0.448) is the stretch target. `test_ood` reported alongside.
3. Reasoning-action consistency and defender-belief accuracy are reported on `val`; these are the new
   numbers this model adds over pi0.5.
4. Every number lands in `VLA/README.md` next to the pi0.5 table.

## Out of scope

RL post-training, the 8B backbone, unicycle action space, multi-frame history, Alpamayo's egomotion /
multi-camera tokenizers, test-time sampling of several trajectories.
