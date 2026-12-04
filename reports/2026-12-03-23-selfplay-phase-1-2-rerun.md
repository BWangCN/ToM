# Self-play RL: output-order rerun, format checks, Phase 1 matrix and Phase 2

2026-12-03, 23:00 EST · branch `selfplay/mia` · commit `2087d8e` · brief: `docs/selfplay_rl_brief.md` (section 15 holds the three amendment blocks)

Run directories are under `/srv/shared/mkim229/ToM/selfplay/runs/`. Every run used `--config configs/selfplay/rerun.yaml`. This one report covers three steps (format checks, Phase 1, Phase 2) because their runs finished within the same two hours; each step has its own gate in section 5.

## 1. Summary

- **The rerun is done and the new checkpoints are as good as the first ones.** Validation loss: attacker 0.712 (first run 0.711), defender 0.5115 (first run 0.5138). Both write the opponent line before the Decision line in 512 of 512 sampled outputs.
- **Phase 1 gates pass.** Malformed outputs are at most 0.27 % in every matchup. SFT against SFT, the attacker wins 0.364. At temperature 0 the same seed gives the same game in 600 of 600 games. `FIRST_LEARNER` is the attacker.
- **The diversity test sends the rollout back to temperature 0.5 without the mask.** Mixed groups: 60 of 64 at 0.5, 61 of 64 at 0.7 with the mask. That is not clearly higher, so by the rule in section 15 all later phases use 0.5 without the mask. The matrix was run at both settings.
- **The defender still plays about 8 points worse through its tokens than through the expert** (default attacker wins 0.272 against the token defender, 0.204 against the expert defender). The attacker is the other way round: 0.39–0.44 through tokens at 0.5, 0.33–0.36 through the expert. Reported as asked; this is no longer a gate.
- **Phase 2 passes with three points Beichen should know about** (section 6): the reproduction limits are met in fp32 but not in bf16; the motion rules for model defenders fail validation and are switched off; and the attacker's `lag` field sits at 68.9 % agreement with the SFT annotation and at chance level (0.21) in the model's own output.
- The Phase 3 sanity runs started at 22:42 (attacker against scripted `l2_bait`, defender against scripted `feint_full`). Their report follows.

## 2. What was done

| Step | Command | Run directory |
| --- | --- | --- |
| SFT targets reordered | `python -m selfplay.sft_order` | `sft_bf/` (207,361 examples, token round trip checked) |
| Rerun, both roles | `selfplay/sft_rerun.sh attacker`, `selfplay/sft_rerun.sh defender` | `ckpt/cr2bf_{att,l2def}_stage{1,2}` |
| Format checks | `python -m selfplay.audit.format_rerun` | `20261203-204652-phase0-format-rerun` |
| Matrix | `python -m selfplay.baseline --path {scripted,token,expert} --set eval_test_v2` | `r1-scripted-…`, `r1-token-T0-…`, `r1-token-T0.5-…`, `r1-token-T0.7-mask-…`, `r1-expert-…` |
| Determinism | the same with `--temperature 0 --set eval_dev_v2`, twice | `r1-token-T0-eval_dev_v2-rep1`, `-rep2` |
| Diversity | `python -m selfplay.diversity --temperature 0.5` and `--temperature 0.7 --mask` | `20261203-205707-…`, `20261203-210526-phase1-diversity` |
| Reproduction test | `python -m selfplay.audit.reproduction` | `20261203-211309-phase2-reproduction` |
| Label validation | `python -m selfplay.audit.label_validation` | `20261203-220137-phase2-label-validation` |
| Belief accuracy, agreement | `python -m selfplay.audit.belief_baseline --runs r1-token-T0.5-eval_test_v2` | `20261203-224731-phase2-belief-baseline` |
| Trainer checks | `python -m selfplay.audit.trainer_checks --role {attacker,defender}` | `20261203-220434-…`, `20261203-221049-phase3-trainer-checks` |

Evaluation sets: `eval_test_v2` (500 scenarios, seeds from 21,000) and `eval_dev_v2` (200 scenarios, seeds from 11,000), both balanced over rho (0.8, 0.95, 1.1, 1.25) and the goal side. Training scenarios take seeds from 10,000,000.

### Rerun cost

| Role | Stage 1 | Stage 2 | Peak memory, stage 1 | Peak memory, stage 2 |
| --- | --- | --- | --- | --- |
| Attacker | 1 h 11 min | 26 min | 38 GiB | 15.5 GiB (batch 16) |
| Level-2 defender | 3 h 34 min | 1 h 33 min | not read during the run | not read during the run |

The memory numbers are `nvidia-smi` readings of the attacker run; a 12-step test of stage 1 reserved 24.5 GiB.

## 3. Results

### 3.1 Format checks on the new checkpoints

512 validation prompts per role and setting.

| | Attacker | Defender |
| --- | --- | --- |
| SFT targets parsed by the grammar | 25,185 of 25,185 | 21,967 of 21,967 |
| Line order in the targets | opponent first, all | opponent first, all |
| Malformed, temperature 0 | 0 of 512 | 0 of 512 |
| Malformed, 0.5 without the mask | 1 of 512 | 0 of 512 |
| Malformed, 0.7 with the mask | 0 of 512 | 0 of 512 |
| Output tokens, 99th percentile / maximum | 81 / 95 | 99 / 99 |
| Stage-2 language model against stage-1, largest weight difference | 0.0 | 0.0 |
| Probability mass the mask removes per step at 0.7, mean / 99th percentile | 0.021 / 0.055 | 0.008 / 0.020 |

The one malformed attacker output at 0.5 has a non-action token inside the action block.

### 3.2 Matrix on `eval_test_v2`: attacker win rate [95 % Wilson], 500 games each

| Attacker | Defender | Expert | Tokens, T 0 | Tokens, T 0.5 | Tokens, T 0.7 + mask |
|---|---|---|---|---|---|
| SFT | SFT | 0.262 [0.225, 0.302] | 0.268 [0.231, 0.308] | 0.364 [0.323, 0.407] | 0.372 [0.331, 0.415] |
| SFT | l1 | 0.364 [0.323, 0.407] | 0.342 [0.302, 0.385] | 0.408 [0.366, 0.452] | 0.380 [0.339, 0.423] |
| SFT | l2_passive | 0.328 [0.288, 0.370] | 0.306 [0.267, 0.348] | 0.390 [0.348, 0.433] | 0.388 [0.346, 0.431] |
| SFT | l2_bait | 0.346 [0.306, 0.389] | 0.368 [0.327, 0.411] | 0.442 [0.399, 0.486] | 0.418 [0.376, 0.462] |
| SFT | l2_both | 0.332 [0.292, 0.374] | 0.352 [0.311, 0.395] | 0.422 [0.379, 0.466] | 0.376 [0.335, 0.419] |
| default | SFT | 0.204 [0.171, 0.242] | 0.304 [0.265, 0.346] | 0.272 [0.235, 0.313] | 0.306 [0.267, 0.348] |
| feint_full | SFT | 0.212 [0.178, 0.250] | 0.298 [0.260, 0.340] | 0.278 [0.241, 0.319] | 0.290 [0.252, 0.331] |
| far_only | SFT | 0.184 [0.152, 0.220] | 0.214 [0.180, 0.252] | 0.206 [0.173, 0.244] | 0.232 [0.197, 0.271] |
| near_only (held out) | SFT | 0.134 [0.107, 0.167] | 0.230 [0.195, 0.269] | 0.250 [0.214, 0.290] | 0.266 [0.229, 0.306] |
| honest_only | SFT | 0.058 [0.041, 0.082] | 0.084 [0.063, 0.112] | 0.076 [0.056, 0.103] | 0.076 [0.056, 0.103] |
| honest_sprint | SFT | 0.056 [0.039, 0.080] | 0.064 [0.046, 0.089] | 0.110 [0.085, 0.140] | 0.082 [0.061, 0.109] |

Scripted against scripted on the same set, for reference: default attacker wins 0.294 against l1, 0.268 against l2_passive, 0.306 against l2_bait, 0.280 against l2_both. The full tables (malformed rates, game lengths, all 24 scripted pairs) are in `reports/assets/2026-12-03-23-selfplay-phase-1-2-rerun/baseline_tables.md`.

![Baseline matrix](assets/2026-12-03-23-selfplay-phase-1-2-rerun/baseline_eval_test_v2.png)

Reading:

- The token attacker at 0.5 beats every scripted defender more often than the scripted default attacker does (0.39–0.44 against 0.27–0.31) and more often than its own expert path (0.33–0.36).
- The token defender at 0.5 holds the default attacker to 0.272. Its scripted teacher (l2_passive) holds it to 0.268, and the expert path to 0.204.
- These numbers are on a new evaluation set and cannot be compared with yesterday's `eval_test` numbers.

### 3.3 Win rate per rho (defender speed over attacker speed), tokens at 0.5, 125 games per cell

| Attacker | Defender | rho 0.8 | rho 0.95 | rho 1.1 | rho 1.25 |
| --- | --- | --- | --- | --- | --- |
| SFT | SFT | 0.464 | 0.440 | 0.304 | 0.248 |
| SFT | l1 | 0.552 | 0.448 | 0.384 | 0.248 |
| SFT | l2_passive | 0.512 | 0.432 | 0.344 | 0.272 |
| SFT | l2_bait | 0.584 | 0.432 | 0.432 | 0.320 |
| SFT | l2_both | 0.592 | 0.432 | 0.392 | 0.272 |
| default | SFT | 0.432 | 0.288 | 0.224 | 0.144 |
| feint_full | SFT | 0.424 | 0.320 | 0.216 | 0.152 |
| default | l2_passive (scripted pair) | 0.392 | 0.248 | 0.248 | 0.184 |

A cell of 125 games has a 95 % interval of about ±0.09. The attacker's win rate falls by 20 to 30 points from the slowest to the fastest defender in every row.

### 3.4 Malformed rate, determinism, diversity

- Malformed rate over the whole matrix: at most 0.07 % at temperature 0, 0.27 % at 0.5 (attacker against l2_both), 0.19 % at 0.7 with the mask. The limit is 2 %.
- Determinism at temperature 0: two runs of three matchups on `eval_dev_v2` gave 600 of 600 identical games (outcome, trajectory and every token; 7,902 decision steps).
- Diversity, 64 `eval_dev_v2` scenarios × 8 games, SFT against SFT:

| Setting | Groups with mixed outcomes | Attacker win rate | Malformed attacker / defender |
| --- | --- | --- | --- |
| 0.5 without the mask | 60 of 64 (93.8 %) | 0.357 | 0.15 % / 0.03 % |
| 0.7 with the mask | 61 of 64 (95.3 %) | 0.357 | 0.15 % / 0.02 % |

One group of 64 is not a clear difference. Following section 15, the rollout and opponent temperature is **0.5 without the mask** from here on (`configs/selfplay/rerun.yaml`). The trainer computes log-probabilities and the KL at the same setting.

### 3.5 Phase 2: reproduction test

100 random records per role from T 0.5 games, log-probabilities recomputed by one teacher-forced pass.

| Role | Arithmetic | Mean abs difference (limit 0.01) | Largest difference (limit 0.1) | Tokens above 0.1 | Passes |
| --- | --- | --- | --- | --- | --- |
| Attacker | bf16 | 0.0196 | 0.831 | 5.8 % | no |
| Attacker | fp32 | 0.0000045 | 0.00013 | 0 | yes |
| Defender | bf16 | 0.0174 | 0.904 | 6.4 % | no |
| Defender | fp32 | 0.0000043 | 0.00029 | 0 | yes |

The fp32 row runs generation and the teacher-forced pass in fp32 on the same records, so the prompt, the image order, the temperature and the cache are right. The bf16 gap is 16-bit rounding between step-by-step generation and a full-sequence pass. The limits are unchanged. The trainer does not use the stored bf16 values as the old policy: before each iteration's updates it recomputes the old log-probabilities with one teacher-forced pass of the same weights, so the first minibatch has log ratio 0.0 exactly (section 3.8).

### 3.6 Phase 2: label validation

**Labels against scripted truth.** In games against a scripted defender the attacker's labels are that defender's own logged belief, mode and lag, so they match the truth by construction. The motion rules meant for model defenders were tested against the same truth, 200 `eval_dev_v2` games per defender type:

| Field | Against l1 | Against l2_passive | Limit |
| --- | --- | --- | --- |
| `committed` | 56.4 % | 54.5 % | 90 % |
| `deceived` | 82.3 % | 81.2 % | 90 % |
| `def_mode` | 87.6 % | 89.1 % | 90 % |

No horizon (0.6, 1.2, 2.0 s) or speed threshold (0.15, 0.3, 0.5) brings `committed` above 63 %. The motion rules are therefore switched off (`labels.use_motion_rules: false`): against a model defender the attacker gets no belief label and no belief loss.

**Labels against the SFT annotation.**

| Role | Field | Agreement | Steps |
| --- | --- | --- | --- |
| Attacker | `committed` | 82.2 % | 50,369 |
| Attacker | `deceived` | 91.9 % | 50,369 |
| Attacker | `def_mode` | 95.8 % | 50,369 |
| Attacker | `lag` | **68.9 %** | 50,369 |
| Defender | `lean` (lag 0, gain 0.25) | **58.9 %** | 35,222 |

`lag`, five disagreeing steps (the label is the defender's true lag; the SFT text holds the attacker's running estimate):

| Episode | Step | SFT annotation | Label |
| --- | --- | --- | --- |
| ep000000 | 12 | 5 | 4 |
| ep000000 | 13 | 5 | 4 |
| ep000000 | 18 | 3 | 4 |
| ep000000 | 19 | 3 | 4 |
| ep000011 | 11 | 5 | 4 |

`lean`, table 3.7 of the diagnosis report redone with lag 0 and gain 0.25 on 1,000 level-2 episodes. Label values: left 40.5 %, right 41.1 %, undecided 18.3 %.

| | SFT says left | SFT says right | SFT says undecided |
| --- | --- | --- | --- |
| Label left | 25.1 % | 10.0 % | 5.4 % |
| Label right | 10.8 % | 24.7 % | 5.7 % |
| Label undecided | 4.6 % | 4.5 % | 9.2 % |

Agreement is 52.5 % in the first third of a game, 56.8 % in the middle, 67.9 % in the last third; 57.6 % in feint games and 67.1 % in honest-control games. Five disagreeing steps, one per kind of disagreement:

| Episode | Step (of) | True goal | Teacher lag, gain | SFT belief → annotation | Recomputed belief → label |
| --- | --- | --- | --- | --- | --- |
| ep000000 | 23 (65) | left | 4, 0.8 | −0.523 → left | −0.028 → undecided |
| ep000001 | 4 (18) | right | 4, 0.8 | −0.192 → left | 0.154 → right |
| ep000002 | 4 (16) | left | 4, 0.1 | 0.05 → undecided | −0.203 → left |
| ep000003 | 2 (16) | right | 3, 0.5 | 0.13 → undecided | 0.182 → right |
| ep000004 | 1 (15) | left | 5, 0.25 | 0.173 → right | 0.145 → undecided |

The disagreement has two sources: the label takes the true goal where the SFT text takes the side the belief points at (21 % of steps), and the fixed lag and gain move the undecided threshold crossing (20 % of steps).

**Agreement rule against the SFT decisions.** Defender 99.8 % (ENGAGE 99.3 %, GUARD 100 %). Attacker 97.5 % (HONEST 98.3 %, CUT 97.5 %, MISDIRECT 99.2 %, JAB 92.9 %, HESITATE 96.0 %, WITHHOLD is not checked). The limit is 95 %.

### 3.7 Phase 2: baseline belief accuracy and agreement of the SFT models

Tokens at 0.5 on `eval_test_v2`, 500 games per matchup. A malformed step counts as wrong.

| Attacker against | `committed` | `deceived` | `lag` | `def_mode` | Agreement rate |
| --- | --- | --- | --- | --- | --- |
| l1 | 0.725 | 0.878 | 0.200 | 0.964 | 0.990 |
| l2_passive | 0.721 | 0.879 | 0.206 | 0.874 | 0.988 |
| l2_bait | 0.725 | 0.883 | 0.209 | 0.962 | 0.990 |
| l2_both | 0.727 | 0.877 | 0.197 | 0.858 | 0.992 |
| SFT defender | no label | no label | no label | no label | 0.982 |

| Defender against | `lean` | Agreement rate |
| --- | --- | --- |
| default | 0.585 | 0.999 |
| feint_full | 0.571 | 0.999 |
| far_only | 0.657 | 0.999 |
| near_only | 0.667 | 0.999 |
| honest_only | 0.842 | 0.999 |
| honest_sprint | 0.841 | 1.000 |
| SFT attacker | 0.539 | 0.997 |

The true lag takes five values in these games (1 to 5, about 20 % each), so the attacker's `lag` accuracy of 0.20 is chance level.

### 3.8 Trainer checks on the new checkpoints

Both roles, both arms, 8 games each: first-minibatch KL 0.0; largest first-minibatch log ratio 0.0; reference and opponent weights unchanged after the update; learner weights changed; in the shared arm every token of a game has the same advantage. Peak memory 51.6 GiB with the learner and the fp32 reference on one GPU (minibatch 2, 8 accumulation steps).

### 3.9 Background: swap test variants (old checkpoints, old `eval_test`, 500 games, defender side)

| Text | Actions | Default attacker wins | feint_full attacker wins |
| --- | --- | --- | --- |
| greedy | tokens (baseline) | 0.302 | 0.336 |
| greedy | expert, one sample (A) | 0.202 | 0.240 |
| greedy | tokens + expert sampling noise (B) | 0.346 | 0.354 |
| greedy | mean of 8 expert samples (C) | 0.160 | 0.150 |

The mean of the expert's samples defends best; adding the expert's sampling noise to the tokens makes them worse. The expert's advantage is in where its distribution is centred, not in its noise.

## 4. Tests

`pytest tests/selfplay`: 36 passed.

## 5. Gates

| Step | Gate | Result |
| --- | --- | --- |
| Format checks | Both checkpoints write the new order and parse | pass |
| Phase 1 | Malformed under 2 % at the rollout setting | pass (at most 0.27 % at 0.5; 0.19 % at 0.7 with the mask) |
| Phase 1 | SFT against SFT between 5 % and 95 % | pass (0.364) |
| Phase 1 | Token path against expert path | reported, no gate (section 15) |
| Phase 2 | Reproduction test | fp32 passes; bf16 exceeds the limits by rounding alone, reported in 3.5 |
| Phase 2 | Labels match scripted truth on 90 % | pass for the labels in use; the motion rules fail and are off |
| Phase 2 | Agreement rule 95 % on the SFT data | pass (99.8 % and 97.5 %) |
| Phase 2 | Agreement with SFT annotation, belief accuracy, agreement rate reported | done (3.6, 3.7) |

`FIRST_LEARNER`: attacker (it wins 0.364 of SFT against SFT; the defender wins 0.636).

Sanity-run opponents (closest to 50 % among the training-set types): attacker against scripted `l2_bait` (0.442); defender against scripted `feint_full` (defender wins 0.722; `near_only` is held out).

## 6. Deviations from the brief, and points for Beichen

1. **Temperature.** 0.5 without the mask instead of 0.7 with it, by the fallback rule of section 15.
2. **Reproduction test in bf16.** The limits are not met in bf16 and are met in fp32. The trainer recomputes the old log-probabilities before each iteration instead of trusting the stored ones.
3. **Motion rules off.** Against a model defender the attacker has no belief labels, so in self-play the attacker's belief loss is zero and only the defender's `lean` is trained. The attacker's belief fields are trained only in games against scripted defenders.
4. **`lag` is below 70 % agreement with the SFT annotation (68.9 %),** and the SFT attacker writes it at chance level. Section 15 says to train it against scripted defenders, and the sanity run does. If you would rather leave it out, it is one line in the config.
5. **`lean` is at 58.9 % agreement with the SFT annotation** with the rule you confirmed. The SFT defender's accuracy against this label is 0.54–0.67 against feinting attackers, so the belief loss will pull hard on this field; in the 8-game check the belief term's gradient was several times larger than the policy-gradient term's.
6. **The KL is computed under the sampling distribution** (temperature 0.5), the same one the log-probabilities use.
7. **The agreement rule only flags contradictions** (for example ENGAGE while moving away). WITHHOLD is never checked.
8. **Hardware.** On this server a direct GPU-to-GPU tensor copy that involves GPU 0 returns zeros. All transfers between devices go through the CPU.
9. The four attacker-side matchups of the T 0, T 0.7 and expert runs were played at 17:30, before the defender's rerun finished, with a temporary config that named the same attacker checkpoint and evaluation set.
10. `eval_dev_v2` has 200 scenarios and `eval_test_v2` 500.

## 7. NOT VERIFIED

- Peak memory of the defender's rerun (not read while it ran).
- The belief-accuracy numbers at T 0 and T 0.7 are in the run directories but are not tabled here.
- The swap-test variants in 3.9 were not repeated on the new checkpoints.

## 8. What comes next

The Phase 3 sanity runs are in progress: 20 iterations per role in the split-credit arm, evaluation on `eval_dev_v2` every 5 iterations. Gate: +10 points with non-overlapping Wilson intervals, belief accuracy not down by more than 5 points, malformed under 2 %, SFT validation loss not up by more than 10 %.
