# Self-play RL, Phase 0: audit

2026-12-02, 18:00 EST · branch `selfplay/mia` · brief: `docs/selfplay_rl_brief.md` (sections 0 and 15 filled in on 2026-12-02)

All run directories below are under `/srv/shared/mkim229/ToM/selfplay/runs/`. All timings and memory numbers were measured on shared GPUs.

## 1. Summary

- A1 to A4 pass and A5 has a plan, so the gate is met. Nothing was trained and no existing file was changed.
- **Sampling at temperature 1.0 without top-p breaks the output format on 43 % of attacker steps and 27 % of defender steps.** At temperature 0.5 it is 0 % and 0.2 %. Phase 1's 2 % gate cannot pass at the brief's `ROLLOUT_TEMPERATURE`; this needs a decision (D-a below).
- **The L2 defender writes no literal true-goal guess.** Its closest field is `leaning <left|right|undecided>`, which in the SFT data equals the true goal on 52 % of steps and the decoy on 27 %. Whether to relabel it with the true goal is a decision (D-b).
- In both roles the Decision line is written before the belief line, so the written belief can influence the action tokens but never the declared decision.
- One training step with all VLM weights in fp32 peaks at 51 GiB (minibatch 8) or 62 GiB (minibatch 16). Only one of the three shared GPUs has had that much free, and not at all times.

## 2. What was done

Code is new only: package `selfplay/`, configs in `configs/selfplay/`, tests in `tests/selfplay/`. Environment `cosmos`; no package was installed.

| Task (brief section 5) | Command | Run directory |
| --- | --- | --- |
| 1, 2, 4: loading, prompt, output grammar, action path | `python -m selfplay.audit.output_format` | `20261202-180121-phase0-output-format` |
| 2, follow-up: malformed rate against temperature | `python -m selfplay.audit.malformed` | `20261202-180448-phase0-malformed` |
| 3: schema map; SFT annotations against simulator truth | `python -m selfplay.audit.sft_beliefs` | `20261202-180517-phase0-sft-beliefs` |
| 5, 6: simulator, determinism, scripted opponents live | `python -m selfplay.audit.sim` | `20261202-175813-phase0-sim` |
| 6: the SFT models live through their action tokens | `python -m selfplay.audit.sim --vla` | `20261202-181410-phase0-sim` |
| 7: throughput | `python -m selfplay.audit.throughput` | `20261202-181147-phase0-throughput` |
| 8: memory dry-run | `python -m selfplay.audit.memory` | `20261202-184821-phase0-memory` |

All commands run from the repository root with `~/miniconda3/envs/cosmos/bin/python`. Each run directory holds `config.yaml`, `run.json` (seed 0, git commit), `log.txt` and `summary.json`. The runs were made on top of commit `a3f6f0f` with the selfplay files uncommitted; this report's commit contains exactly that code, except two edits made after the runs that change no measured number (the proposed values in `base.yaml`, and a warning fix in `memory.py`).

Two earlier `phase0-output-format` directories (`175723`, `175929`) are runs that a neighbour job pushed out of GPU memory; they hold no results.

## 3. Results

### 3.1 Model input and output

- **Loading.** Both checkpoints are `FeintVLA` (Alpamayo 1.5 wrapper) around a Cosmos-Reason2-2B VLM (`Qwen3VLForConditionalGeneration`): 2.13 B weights, of which 0.41 B vision encoder and projector and 1.72 B language model, stored in fp32. The stage-2 checkpoints add a 0.42 B flow-matching expert.
- **Stage 1 and stage 2 hold the same VLM.** Maximum absolute weight difference 0.0 for both roles. So the token path of `…_stage1/final` and the expert path of `…_stage2/final` share one VLM.
- **Input.** One 256 × 256 frame (64 image tokens) and one line of text. No history: the frame carries a 5-step motion trail of both robots. The prompt is 130 tokens for the attacker and 141 for the defender.

```text
attacker: You are the blue robot. Your goal is the LEFT green square. The orange robot tries to intercept you.
          State: x=0.491 y=0.115 theta=1.57 v=0.00 omega=0.00
defender: You are the orange robot. The blue robot is heading for one of the two green squares, but you are not told which. Intercept it before it gets there.
          State: x=0.611 y=0.683 theta=-1.57 v=0.00 omega=0.00
```

- **The true goal** is stated only in the attacker's instruction ("LEFT" / "RIGHT"). Both goals are drawn identically in the frame.
- **Generation settings of the SFT evaluations** (the reported 0.325 / 0.777 / 0.248): expert path, reasoning sampled at temperature 0.6 with top-p 0.98, trajectory tokens masked out of the reasoning, then the expert denoises the action chunk; the first 2 of 8 commands are executed. The checkpoints' shipped generation config has `top_k = 50`; the selfplay loader replaces it with a neutral one so nothing leaks into sampling.
- **The 0.777** comes from `VLA/outputs/cr2l2def_passive_stage2/final` (expert path) against the scripted attacker on the 560 released `test_id` episodes (`VLA/outputs/l2def/passive/eval_cr2l2def_test_id.log`).

### 3.2 Output grammar

```text
<|cot_start|>Decision: …\n{opponent line}\nBecause: …<|cot_end|><|traj_future_start|><iN> × 16<|traj_future_end|>
```

Raw examples at temperature 0 (validation prompts):

```text
attacker  <|cot_start|>Decision: HONEST\nDefender: left, not deceived, lag ~3, ENGAGE, cut safe\nBecause: Stay on line for the left goal; it is committed left.<|cot_end|><|traj_future_start|><i52><i230><i52><i230><i52><i230><i52><i230><i52><i230><i52><i230><i52><i230><i52><i230><|traj_future_end|>
attacker  <|cot_start|>Decision: HONEST\nDefender: none, not deceived, lag ~1, GUARD, cut unsafe\nBecause: Keep running to the right goal.<|cot_end|><|traj_future_start|><i158><i251> × 8<|traj_future_end|>
defender  <|cot_start|>Decision: ENGAGE\nAttacker: leaning left 0.40, close 0.22, seen ~3 steps late, thinks I guard none, bait off\nBecause: It is within reach and has no cut left, so I drive straight at where I expect it to be now.<|cot_end|><|traj_future_start|><i62><i237><i56><i232><i50><i229><i47><i226><i43><i223><i40><i220><i36><i216><i33><i212><|traj_future_end|>
defender  <|cot_start|>Decision: GUARD right\nAttacker: leaning right 0.47, far 0.39, seen ~3 steps late, thinks I guard right, bait off\nBecause: It is still outside my engage radius, so I hold the guard line between the goals at depth 0.50, shaded toward the right as its heading and position suggest.<|cot_end|><|traj_future_start|><i68><i179><i33><i178><i9><i175><i4><i157><i2><i148><i1><i141><i1><i139><i1><i139><|traj_future_end|>
```

| Role | Line | Field | Values in the SFT data |
| --- | --- | --- | --- |
| attacker | Decision | mode | HONEST, CUT, JAB, MISDIRECT, WITHHOLD, HESITATE |
| | | side (optional) | left, right |
| | Defender | committed | left, right, none |
| | | deceived | deceived, not deceived |
| | | lag | integer |
| | | def\_mode | GUARD, ENGAGE |
| | | cut | safe, unsafe |
| | Because | free text | |
| defender | Decision | mode | GUARD, ENGAGE |
| | | side (after GUARD) | left, right, undecided |
| | | tag (optional) | holding, hedged |
| | Attacker | lean, conf | left, right, undecided; two decimals |
| | | range, dist | far, close; two decimals |
| | | lag | integer |
| | | thinks\_i\_guard | left, right, none |
| | | bait | off (constant in this variant) |
| | Because | free text | |

The parser (`selfplay/grammar.py`) is one strict regular expression per role. It matches every SFT target read: 0 misses of 25,185 attacker targets and 0 of 21,967 defender targets (every other example for the attacker, every sixth for the defender).

**Order matters.** The Decision line comes first and the belief line second. The model declares its decision before it writes its belief, so the belief can condition only the Because text and the action tokens. In the defender's SFT data the Decision side equals `lean` on every GUARD step (88,680 of 88,680). This bears on the Phase 5 intervention test and on D3.

### 3.3 Schema map

`configs/selfplay/schema_map.yaml` holds the full map with draft label rules. In short:

| Role | belief | decision | other |
| --- | --- | --- | --- |
| attacker | committed, deceived, lag, def\_mode | mode, side | cut, Because |
| defender | lean | mode, side, tag | conf, range, dist, lag, thinks\_i\_guard, bait, Because |

The 16 action tokens are `action` in both roles.

How the SFT annotations relate to the simulator's truth, on the SFT training data:

| Field | Draft label | SFT annotation equals the label |
| --- | --- | --- |
| attacker `committed` | sign of the scripted defender's belief, "none" below 0.4 | 82.2 % of 50,369 steps |
| attacker `deceived` | the committed label is the decoy side | 91.9 % |
| attacker `def_mode` | the mode the defender's rule returned | 95.8 % |
| attacker `lag` | the scripted defender's tau | 68.9 % |
| defender `lean` | the true goal | 52.4 % of 131,800 steps (decoy 26.9 %, undecided 20.7 %) |

`lean` by thirds of the game: 37 %, 56 % and 65 % equal the true goal. Two fields fall below the 70 % line of section 7 (`lag`, `lean`), so whether they are trained is Beichen's call.

### 3.4 Action path (A1)

- The VLM emits 16 tokens `<i0>` … `<i255>` (token ids 151669 to 151924): 8 simulator steps × (cx, cy). Bin k decodes to k / 255 × 2 − 1, a desired velocity as a fraction of top speed in the arena frame. One decision step executes the first 2 commands (0.2 s); the SFT data has one example per simulator step (0.1 s), and all reported evaluations re-query every 2.
- A separate continuous decoder exists (the expert) and is not used on the token path.
- Every generated token comes back with its log-probability under softmax(logits / T). `generate()` applied nothing else: processed scores equal logits / T exactly, no logit masked, on 20 samples per role at T = 0 and T = 1.

### 3.5 Malformed outputs against temperature

512 validation prompts per setting, full-softmax sampling unless a top-p is given:

| Temperature | top-p | attacker malformed | defender malformed |
| --- | --- | --- | --- |
| 0 | off | 0.0 % | 0.0 % |
| 0.3 | off | 0.0 % | 0.0 % |
| 0.5 | off | 0.0 % | 0.2 % |
| 0.7 | off | 2.7 % | 1.0 % |
| 0.85 | off | 11.7 % | 6.4 % |
| 1.0 | off | 43.0 % | 27.0 % |
| 0.6 | 0.98 (the SFT evaluation setting) | 0.0 % | 0.0 % |
| 1.0 | 0.98 | 19.1 % | 7.2 % |

At temperature 1.0, 90 % of the attacker's faults (196 of 217) and 85 % of the defender's (113 of 133) are an ordinary text token sampled inside the action block. Example:

```text
…<|cot_end|><|traj_future_start|><i170><i248><i171><i244><i168><i245><i177><i245>.Invariant: h=14.71, vi=2.54, so the window is open; this is the span
```

Live games at temperature 1.0 show the same: 37 to 40 % of the attacker's decision steps and 21 to 30 % of the defender's were malformed and executed a zero command (table in 3.7).

### 3.6 Simulator (A2)

- **Interface.** `feint_def.duel.DuelEnv(split)`: `reset(index)` returns both observations; `step_both(att_action, def_action)` advances one simulator step. A scripted attacker runs inside the env with `scripted_attacker=True`.
- **Control rate.** dt = 0.1 s; a decision step covers 2 simulator steps. Jackal unicycle kinematics, top speed 0.25 arena units/s (2 m/s in an 8 m arena).
- **Termination**, checked in this order: `win` (attacker within 0.05 of the true goal), `loss_capture` (within 0.0625 of the defender), `loss_decoy` (attacker reaches the decoy goal), `timeout` at 200 simulator steps.
- **Who wins.** The existing code scores every outcome other than `win` as a defender win, timeout included. No game ends as neither, so z is never 0.
- **Determinism.** 15 games replayed twice (both sides external with a fixed action sequence, scripted against scripted L1, scripted against scripted L2; 5 scenarios each): identical states, frames and outcomes in all 15.
- **Time.** 5.5 ms per simulator step with both rule policies and rendering, single thread.
- **A scenario is a seed.** `episode_setup` derives everything from `seed = seed_offset + index`: layout, start poses, true goal (index parity), the defender type, and the attacker's view lag. The defender type also sets the defender's body: rho scales its speed and acceleration limits from 0.8 to 1.25 of the attacker's, for a neural defender too.
- **Seeds already in use.** SFT training data: 0 to 3,999. Validation: 1,000,000 to 1,000,399. `test_id`: 2,000,000 to 2,000,799. `test_ood`: 3,000,000 to 3,000,399. These collide with the brief's seed ranges (D-f).

### 3.7 Scripted policies (A4)

- **Defender.** `GreedyDefender` (level 1) with a type (tau, g, rho, depth, law): 5 × 4 × 4 × 3 × 2 = 480 types. The SFT data used 16 of the 20 (tau, g) combinations; 4 were held out for `test_id`, and `test_ood` uses tau 6 to 7. `L2Defender` adds three variants: passive, bait, both.
- **Attacker.** `Attacker` with kinds default, feint\_full, far\_only, near\_only, honest\_only, and a per-episode style (feint rate, patience, aggression; 15 % honest controls). Plus the honest sprint baseline.

Each ran live for 10 games on validation scenarios (attacker wins of 10; mean length in simulator steps):

| Scripted policy under test | Opponent | Attacker wins | Mean length |
| --- | --- | --- | --- |
| defender L1, law pure | scripted attacker | 2 | 34.2 |
| defender L1, law bearing | scripted attacker | 4 | 32.7 |
| defender L2 passive | scripted attacker | 0 | 32.2 |
| defender L2 bait | scripted attacker | 2 | 34.0 |
| defender L2 both | scripted attacker | 1 | 31.5 |
| attacker default | defender L1 | 1 | 33.1 |
| attacker feint\_full | defender L1 | 4 | 37.2 |
| attacker far\_only | defender L1 | 3 | 32.2 |
| attacker near\_only | defender L1 | 6 | 40.8 |
| attacker honest\_only | defender L1 | 1 | 25.1 |
| attacker default, honest-control episodes | defender L1 | 3 | 36.6 |
| attacker honest sprint | defender L1 | 1 | 25.0 |

The SFT models through their action tokens at temperature 1.0, one game at a time (10 games each). These are not baselines: with a third of the steps malformed they mostly show that the loop runs.

| Matchup | Attacker wins | Decision steps per game | Malformed steps |
| --- | --- | --- | --- |
| SFT attacker vs defender L1 | 1 | 34.3 | attacker 126 of 343 |
| SFT attacker vs defender L2 passive | 0 | 37.1 | attacker 149 of 371 |
| scripted attacker vs SFT defender | 9 | 24.7 | defender 73 of 247 |
| honest sprint vs SFT defender | 3 | 13.2 | defender 36 of 132 |
| SFT attacker vs SFT defender | 1 | 38.5 | attacker 147 of 385, defender 80 of 385 |

For comparison, the existing expert-path duels average 31.5 simulator steps, about 16 decision steps per game (`VLA/outputs/duel/cr2_vs_cr2l2def_passive.jsonl`).

### 3.8 Throughput

Token path, temperature 1.0, reasoning plus 16 action tokens, one GPU, 3 repetitions after a warm-up:

| Batch | attacker s/step | attacker tokens/s | attacker peak GiB | defender s/step | defender tokens/s | defender peak GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.08 | 73 | 4.0 | 1.28 | 73 | 4.4 |
| 8 | 1.23 | 462 | 4.2 | 1.37 | 543 | 4.3 |
| 32 | 1.32 | 1,648 | 4.9 | 1.54 | 1,953 | 5.0 |
| 64 | 1.45 | 2,852 | 5.8 | 1.65 | 3,679 | 6.0 |
| 128 | 1.80 | 4,768 | 7.7 | 2.04 | 5,932 | 8.1 |
| 256 | 2.81 | 6,138 | 11.3 | 3.21 | 7,591 | 12.1 |
| 512 | 4.86 | 6,998 | 18.6 | 5.75 | 8,431 | 20.2 |

Tokens per decision step: attacker 57 at the median of the SFT targets (99th percentile 81), defender 96 (99th percentile 99). 512 was the largest batch tried and it fit.

### 3.9 Memory dry-run (A5)

One update of all 2.13 B VLM weights: fp32 master weights, bf16 autocast, AdamW at 1e-6, the four loss terms in shape, 242-token sequences (the longest in the SFT data), with a frozen bf16 reference copy loaded for the KL term.

| Minibatch | SFT minibatch | Peak allocated | Peak reserved | Seconds |
| --- | --- | --- | --- | --- |
| 4 | 1 | 44.8 GiB | 46.2 GiB | 1.09 (includes first-call overhead) |
| 8 | 2 | 51.5 GiB | 55.7 GiB | 0.59 |
| 16 | 4 | 62.0 GiB | 65.5 GiB | 0.82 |
| 32 | 8 | 83.1 GiB | 88.3 GiB | 1.39 |
| 64 | 16 | out of memory with 105 GiB free | | |

- Gradient checkpointing changed neither the peak nor the time (51.5, 62.0, 83.1 GiB again).
- After one step at 1e-6, 91 to 95 % of the entries of the largest weight tensor had changed in fp32; cast to bf16, 0.005 to 0.06 % would have. This confirms the brief's reason for fp32 master weights.
- KL to the reference at initialisation: 0.0008 to 0.0017 nats per token before the first update. That is above the 1e-4 limit of the Phase 3 KL test, because the reference here is a bf16 copy and the learner is fp32 (D-g).

**Plan.** One process on one GPU holds the fp32 learner, the bf16 reference and one bf16 opponent, and alternates rollouts and updates. The learner itself generates the rollouts under autocast, so the stored log-probabilities come from the weights that are trained. Estimated need: 62 GiB + 4.3 GiB opponent at minibatch 16, so 80 GiB free with the 20 % margin; 67 GiB at minibatch 8 with gradient accumulation. During this audit free memory per GPU moved between 32 and 105 GiB; only GPU 1 ever had 67 GiB. The operator's own `bridge_server.py` holds 21 GiB on each of the three GPUs.

### 3.10 Projected iteration time

From `t_iteration = steps_per_game × ceil(S·G / B) × (t_gen_learner + t_gen_opponent) + t_sim + t_update`, with minibatch 16 at 0.82 s:

| Run | Games | B | At 16 decision steps per game | At 38.5 decision steps per game |
| --- | --- | --- | --- | --- |
| Smoke iteration (S 2, G 4) | 8 | 8 | 42 s + 1 s + 7 s ≈ 0.8 min | 100 s + 3 s + 16 s ≈ 2 min |
| Pilot iteration (S 8, G 8) | 64 | 64 | 50 s + 11 s + 52 s ≈ 1.9 min | 119 s + 27 s + 126 s ≈ 4.5 min |

One pilot arm is 80 iterations: 2.5 to 6 hours plus the end-of-turn evaluations. The lower figure uses the game length of the existing expert-path duels, the upper one the length seen at temperature 1.0 with a third of the steps malformed. Games run in lockstep, so the batch shrinks as games end and both figures lean high.

### 3.11 Proposed values for the settings "measured in Phase 0"

| Setting | Proposal | Basis |
| --- | --- | --- |
| `MAX_NEW_TOKENS` | attacker 97, defender 115 | 99th percentile of the SFT output length (81, 99) + 16 |
| Reasoning cadence | one decision step every 2 simulator steps (0.2 s) | the cadence of every reported SFT evaluation |
| `PREDICT_HORIZON` | 1.2 s | the scripted attacker's own 12-step look-ahead |
| Label thresholds | commit 0.4, lean 0.15, engage radius 0.30, lateral speed 0.3 of top speed | existing constants of the simulator and the SFT text |
| Minibatch size | 16, or 8 with accumulation when less memory is free | 62 and 51 GiB peak |
| Rollout batch | 64 | one pilot iteration in one batch |

These are written into `configs/selfplay/base.yaml` and `schema_map.yaml` as proposals.

## 4. Tests

- `python -m pytest tests/selfplay -q`: 12 passed. They cover the grammar parser and its malformed cases, action decoding against the SFT quantiser, the config and section-11 keys, the seed rule, schema map against parser, the GPU margin rule, simulator determinism, and every scripted attacker kind running live.
- Existing suite `VLA/tests`: 22 passed in the `cosmos` environment and 15 passed in the `lerobot` environment (the pi0.5 tests import `lerobot`). The 2 GPU smoke tests in `test_cr2_model_smoke.py` were not run.

## 5. Gate

| Condition | Met | Evidence |
| --- | --- | --- |
| A1: the action is discrete tokens with a computable log-probability | Yes | 16 tokens per step; log-probabilities recorded; sampling verified exact (3.4) |
| A2: closed-loop simulator, reproducible from a seed | Yes | 15 of 15 replays identical (3.6) |
| A3: the written guess parses into closed value sets by a deterministic rule | Yes | 0 grammar misses in 47,152 SFT targets; numeric fields are marked `other` or integer (3.2) |
| A4: scripted policies run as live opponents | Yes | 12 policy settings × 10 games, and against the SFT models (3.7) |
| A5: a workable memory plan | Yes, conditionally | 67 to 80 GiB free on one GPU; available only part of the time on the shared machine (3.9) |
| A checkable `belief` field exists | Attacker yes; defender only `lean` | 3.3, D-b |
| A `decision` field exists | Yes, both roles | 3.2 |

The gate is met. Phase 1's own gate (malformed below 2 %) will fail at temperature 1.0 as the brief stands.

## 6. Deviations

- **Shared GPUs.** Jobs ran on GPUs that other jobs were using, as section 15 allows. Two audit runs were pushed out of memory by a neighbour job and rerun.
- **The 20 % margin was not applied to the memory dry-run**, because the peak was what it measured. It took the freest GPU that held a 36 GiB estimate.
- **Run directories record a dirty tree.** The audit ran before the phase's commit, so `run.json` names commit `a3f6f0f` plus uncommitted selfplay files.
- **`MAX_NEW_TOKENS` is per role** (97 and 115) instead of one value.
- **Task 6** ran the scripted policies against each other and against the SFT models one game at a time; the batched arena is Phase 1.
- **No figures.** The repository's `.gitignore` excludes `*.png`; figures under `reports/assets/` will need a format decision or an ignore exception in a later phase.
- **Beyond the brief:** the temperature sweep (3.5) and the SFT-annotation table (3.3) were added because they decide Phase 1 and Phase 2 choices.

## 7. NOT VERIFIED

- Win rates of the token path at any temperature on an evaluation set. The 10-game rows in 3.7 are not baselines.
- Whether the expert path reproduces 0.325 / 0.777 / 0.248 in a new arena (Phase 1).
- Why gradient checkpointing does not lower the peak. A likely cause is that the peak sits in the vocabulary-sized logits (151,000 entries per generated token), not in the transformer activations; this was not measured.
- Batch sizes above 512, and throughput with two models on one GPU at once.
- The draft label rules for a neural opponent (`committed` and `def_mode` from motion) have not been implemented or validated.
- An agreement rule that classifies executed motion into the attacker's six decision modes. Whether 95 % is reachable is unknown.
- The two GPU smoke tests of the existing suite.

## 8. Decisions needed from Beichen

**D-a. Sampling temperature (blocks Phase 1's gate).** At 1.0 with full-softmax sampling a third of the steps are malformed.

1. Lower `ROLLOUT_TEMPERATURE` and `OPPONENT_TEMPERATURE` to 0.5: 0.0 % and 0.2 % malformed, the distribution stays exact, exploration is narrower.
2. Keep 1.0 and constrain the frame: inside the action block only the 256 action tokens are allowed, outside it none of them. The log-probability stays exact if the trainer applies the same mask. This removes about 87 % of the faults, which leaves roughly 4 to 5 % malformed at 1.0, still above 2 %.
3. Both: 0.7 with the mask.

Recommendation: option 1 at 0.5, and Phase 1 also measures 0.7 with and without the mask so the choice can be revisited with win rates.

**D-b. The defender's belief field.** `lean` is the only candidate for a true-goal guess, and in SFT it means "where the attacker appears to be heading" (52 % true goal, 27 % decoy, 21 % undecided).

1. Label `lean` with the true goal at every step. The belief loss then pulls it away from "undecided" and from the decoy during feints. The Decision side, which equals `lean` in all SFT data and is written first, is trained by the outcome only, so the two can come apart.
2. Label `lean` with the true goal only once the log holds evidence (for example from the step the attacker's final approach starts), and leave earlier steps unlabelled.
3. Label `lean` with the scripted rule's belief recomputed from the attacker's trajectory. It reads only the log and keeps the SFT meaning, but it is the apparent heading, not the hidden fact.
4. Mark `lean` as `other`. The defender then has no belief field and D6 applies.

Recommendation: option 1, as section 15 describes, with the SFT agreement (52 %) reported in Phase 2 as section 7 requires.

**D-c. `thinks I guard <side>`.** Marked `other` as instructed. Two rules read only the log: the scripted attacker's own logged estimate (available against scripted attackers only, 20 % of groups), or the mirrored estimator run on the finished game's trajectories (how SFT annotated it; against a neural attacker it labels what a scripted attacker would have thought). Recommendation: keep `other` for the pilot.

**D-d. Attacker `cut safe/unsafe`.** Marked `other`: its truth is a counterfactual (would a sprint started now have won?). It can be labelled by re-simulating from that step, exactly against scripted defenders and at the cost of model calls against neural ones. Recommendation: keep `other` for the pilot.

**D-e. Attacker `lag` and `committed` against a neural defender.** A neural defender has no lag parameter, so the draft rule returns no label for `lag` there, and labels `committed` from the defender's motion over the next 1.2 s. `lag` also agrees with SFT on only 68.9 %. Recommendation: train `lag` against scripted defenders only; validate the motion rule in Phase 2 before trusting `committed` against neural defenders.

**D-f. Seed ranges.** The simulator's seeds 0 to 3,999 are the SFT training episodes and 1,000,000 to 3,000,399 are its validation and test episodes. Recommendation: evaluation seeds 10,000 to 99,999 and training seeds from 10,000,000, which keeps the brief's rule (evaluation below 100,000, training from 1,000,000) and touches no SFT episode.

**D-g. Reference precision for the KL term.** A bf16 reference against an fp32 learner gives about 0.001 nats per token at initialisation, above the 1e-4 limit of the Phase 3 KL test. An fp32 reference costs about 4.3 GiB more. Recommendation: fp32 reference.

**D-h. The scenario's defender body.** The scenario's defender type sets the defender's speed ratio (0.8 to 1.25) for neural defenders too, as in the existing duels. Recommendation: keep it as part of the scenario and balance the evaluation sets over it.

## 9. What comes next

Phase 1 (arena and baselines) needs:

- D-a decided, or agreement that Phase 1 measures temperatures 0, 0.5, 0.7 and 1.0 and the gate is read at the chosen one;
- D-f decided before the evaluation sets are written to files;
- a GPU with about 15 GiB free for baselines (two bf16 models and a batch of 64); the 67 to 80 GiB requirement starts in Phase 3.
