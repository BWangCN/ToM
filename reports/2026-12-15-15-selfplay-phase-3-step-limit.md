# Self-play RL, Phase 3: the sanity run works with fewer optimizer steps per iteration

2026-12-15, 15:00 EST · branch `selfplay/mia` · code at commit `09f6a44` · brief: `docs/selfplay_rl_brief.md`

This report follows `reports/2026-12-04-02-selfplay-phase-3-sanity.md`, where both sanity runs failed. Run directories are under `/srv/shared/mkim229/ToM/selfplay/runs/`.

**Read this first.** The brief says to stop after a failed gate until you decide. The runs below were made without your answer, as tests, at Mia's direction. They change three trainer settings that the brief fixes. Section 8 asks you to accept or reject each change. Nothing here is self-play yet: every run trains one role against one fixed scripted opponent.

## 1. Summary

- **Cause of the failed sanity runs: too many optimizer steps per iteration.** With the brief's batch of 16 records, one iteration made 50 to 200 weight updates on the same games. A control run with the game outcomes shuffled collapsed in the same way (attacker 0.455 → 0.140), so the collapse did not come from the outcome signal.
- **With at most 8 optimizer steps per iteration and 256 games per iteration, both roles improve and stay stable for 60 iterations.** Malformed outputs stay under 0.2 %, and the SFT validation loss moves by −1.2 % (attacker) and +2.3 % (defender).
- **Attacker: gate met.** On 500 unseen `eval_test_v2` games against `l2_bait`, the win rate is 0.402 for the SFT model and 0.592 at iteration 30 (+19.0 points, intervals do not overlap).
- **Defender: improved, gate not met.** On the same test set against `feint_full`: 0.718 → 0.778 at iteration 30 (+6.0 points, intervals overlap; paired test p = 0.018). On the dev set at iteration 60: 0.730 → 0.840, with the intervals overlapping by 0.004.
- `lag` was left out of the attacker's belief loss. With it, the policy moved three times as far from the SFT model and `lag` accuracy stayed at chance. One seed per run throughout.

## 2. What was done

All runs use the checkpoints and settings of `configs/selfplay/rerun.yaml` (temperature 0.5 without the mask, split credit, learning rate 1e-6, loss weights unchanged) plus the changes in the table. "Brief setting" is the failed sanity run.

| Run | Role and opponent | Changes from the brief setting | Iterations |
| --- | --- | --- | --- |
| `sanity-att-l2bait` (previous report) | attacker vs `l2_bait` | none: 64 games, 50–200 optimizer steps per iteration | 19 |
| `test-att-shuffle` | attacker vs `l2_bait` | outcomes shuffled inside each scenario group (control) | 10 |
| `test-att-steps8-nolag` | attacker vs `l2_bait` | at most 8 optimizer steps; `lag` out of the belief loss | 30 |
| `test-att-steps8-lag` | attacker vs `l2_bait` | at most 8 optimizer steps | 10 |
| `test-att-s32-lr3e6` | attacker vs `l2_bait` | 8 steps; no `lag`; 256 games; learning rate 3e-6 | 10 |
| `test-att-s32-lr1e6` | attacker vs `l2_bait` | 8 steps; no `lag`; 256 games | 60 |
| `test-def-s32-lr1e6` | defender vs `feint_full` | 8 steps; 256 games | 60 |

What the three changes mean:

- **At most 8 optimizer steps per iteration** (`train.max_optimizer_steps: 8`). The minibatch stays at 2 records; gradients are accumulated so that one pass over the iteration's records takes 8 steps. One step then averages about 140 records at 64 games and about 570 records at 256 games, where the brief has 16.
- **256 games per iteration** (`--S 32 --G 8`): 32 scenarios with 8 games each, where the brief has 8 scenarios.
- **`lag` out of the belief loss** (`train.belief_skip_fields: [lag]`). The field is still written, scored and reported.

Commands for the two main runs (the settings are now in `configs/selfplay/steps8.yaml`):

```text
python -m selfplay.train --config configs/selfplay/steps8.yaml --role attacker --opponent scripted:l2_bait \
    --name test-att-s32-lr1e6 --arm split --S 32 --G 8 --iters 60 --eval-every 5
python -m selfplay.train --config configs/selfplay/steps8.yaml --role defender --opponent scripted:feint_full \
    --name test-def-s32-lr1e6 --arm split --S 32 --G 8 --iters 60 --eval-every 5
python -m selfplay.audit.checkpoint_test --gpu 0 --out eval_test_v2.json \
    --job defender:feint_full:test-def-s32-lr1e6 --job attacker:l2_bait:test-att-s32-lr1e6
```

Both main runs were made in two parts, iterations 0–30 and then 30–60 with `--resume`. One iteration takes 14.5 minutes for either role (peak 47.6 GiB allocated, about 95 GiB reserved on the GPU).

Code added in commit `09f6a44`: the three trainer options (off by default), two more fields in the evaluation rows, `selfplay/audit/checkpoint_test.py`, and `selfplay/rounds.py`, the self-play driver of brief section 9, which is written and smoke-tested but has not been run at full size (section 9).

## 3. Results

### 3.1 Before and after, win rate on `eval_dev_v2`

![Win rate against the fixed scripted opponent, brief setting and new setting](assets/2026-12-15-15-selfplay-phase-3-step-limit/win_rate.png)

### 3.2 Why the brief setting collapsed

Attacker against `l2_bait`, 200 `eval_dev_v2` games, win rate [95 % Wilson interval]. KL is the mean KL to the SFT reference in nats per token over iterations 5 to 9.

| Run | Optimizer steps per iteration | Iteration 0 | 5 | 10 | KL |
| --- | --- | --- | --- | --- | --- |
| Brief setting | 50–200 | 0.455 [0.387, 0.524] | 0.195 [0.146, 0.255] | 0.395 [0.330, 0.464] | 0.143 |
| Outcomes shuffled | 56 | 0.455 | 0.350 [0.287, 0.418] | 0.140 [0.099, 0.195] | 0.139 |
| 8 steps, with `lag` | 8 | 0.455 | 0.395 [0.330, 0.464] | 0.445 [0.378, 0.514] | 0.065 |
| 8 steps, no `lag` | 8 | 0.455 | 0.395 [0.330, 0.464] | 0.495 [0.426, 0.564] | 0.016 |

- **The collapse does not need the outcome signal.** In the shuffled run the credit keeps its distribution and loses its meaning, and the win rate still falls to 0.140. Games did not get longer (19.0 decision steps at iteration 0, 16.1 at iteration 10), so the model did not learn to stall. It simply got worse.
- **The step limit alone stops the collapse.** With 8 steps, the largest change of one choice token's log-probability inside an iteration drops from 20–30 nats to about 2.
- **`lag` adds drift and nothing else.** With `lag` in the loss, 85 % of labelled steps are relabelled (24–30 % without it), the KL is 0.065 where the run without it has 0.016 at the same iterations, and `lag` accuracy is 0.212 after 10 iterations (chance is 0.20).
- **The step limit alone does not make the attacker learn.** With 64 games per iteration the run without `lag` stays flat for 30 iterations: evaluations 0.395, 0.495, 0.440, 0.340, 0.450, 0.530, and a training win rate between 0.43 and 0.48 throughout.
- **A higher learning rate did not help.** With 256 games and 3e-6, the evaluations were 0.455 and 0.460 at iterations 5 and 10, and single tokens again moved by up to 27 nats.

This agrees with cause 1 of the previous report (step size). AdamW moves each weight by about the learning rate per step whatever the gradient's size, so gradient clipping does not limit the step, and 50 to 200 steps on 16 records each turn noise into full-size moves.

### 3.3 Main runs, `eval_dev_v2` (200 games)

**Attacker against `l2_bait`** (`test-att-s32-lr1e6`)

| Iteration | Win rate | `committed` | `deceived` | `lag` | `def_mode` | Agreement | Malformed | SFT val loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (SFT) | 0.455 [0.387, 0.524] | 0.722 | 0.904 | 0.230 | 0.956 | 0.987 | 0.16 % | 0.7096 |
| 10 | 0.510 [0.441, 0.578] | 0.768 | 0.866 | 0.223 | 0.977 | 0.986 | 0.12 % | +0.2 % |
| 20 | 0.580 [0.511, 0.646] | 0.770 | 0.875 | 0.211 | 0.978 | 0.994 | 0.12 % | −0.2 % |
| 30 | 0.615 [0.546, 0.680] | 0.778 | 0.880 | 0.216 | 0.979 | 0.994 | 0.16 % | −0.4 % |
| 40 | 0.605 [0.536, 0.670] | 0.793 | 0.894 | 0.234 | 0.977 | 0.993 | 0.11 % | −1.0 % |
| 50 | 0.660 [0.592, 0.722] | 0.779 | 0.887 | 0.213 | 0.983 | 0.989 | 0.16 % | −0.8 % |
| 60 | 0.610 [0.541, 0.675] | 0.782 | 0.884 | 0.213 | 0.984 | 0.994 | 0.09 % | −1.2 % |

**Defender against `feint_full`** (`test-def-s32-lr1e6`)

| Iteration | Win rate | `lean` | Agreement | Malformed | SFT val loss |
| --- | --- | --- | --- | --- | --- |
| 0 (SFT) | 0.730 [0.665, 0.787] | 0.575 | 0.999 | 0.14 % | 0.5251 |
| 10 | 0.745 [0.680, 0.800] | 0.617 | 0.999 | 0.12 % | +1.7 % |
| 20 | 0.770 [0.707, 0.823] | 0.697 | 0.999 | 0.09 % | +2.2 % |
| 30 | 0.725 [0.659, 0.782] | 0.730 | 0.998 | 0.38 % | +2.0 % |
| 40 | 0.800 [0.739, 0.850] | 0.752 | 0.998 | 0.03 % | +2.7 % |
| 50 | 0.800 [0.739, 0.850] | 0.739 | 0.997 | 0.13 % | +2.1 % |
| 60 | 0.840 [0.783, 0.884] | 0.741 | 0.999 | 0.03 % | +2.3 % |

Evaluations were made every 5 iterations; the rows in between are in each run's `metrics.jsonl`.

### 3.4 Training statistics, means over blocks of ten iterations

| Role | Iterations | Training win rate | KL to reference | Groups with both outcomes | Largest log ratio inside an iteration |
| --- | --- | --- | --- | --- | --- |
| Attacker | 0–9 | 0.491 | 0.012 | 75 % | 2.6 |
| Attacker | 10–19 | 0.552 | 0.019 | 64 % | 2.2 |
| Attacker | 20–29 | 0.581 | 0.022 | 66 % | 7.8 |
| Attacker | 30–39 | 0.628 | 0.025 | 65 % | 14.0 |
| Attacker | 40–49 | 0.625 | 0.029 | 62 % | 4.5 |
| Attacker | 50–59 | 0.614 | 0.032 | 62 % | 5.3 |
| Defender | 0–9 | 0.718 | 0.054 | 78 % | 22.7 |
| Defender | 10–19 | 0.775 | 0.066 | 68 % | 3.8 |
| Defender | 20–29 | 0.781 | 0.070 | 70 % | 23.4 |
| Defender | 30–39 | 0.799 | 0.082 | 69 % | 5.3 |
| Defender | 40–49 | 0.823 | 0.090 | 63 % | 3.3 |
| Defender | 50–59 | 0.809 | 0.086 | 65 % | 3.0 |

- The attacker's training win rate rises until about iteration 30 and is flat afterwards. The defender's goes from 0.72 to 0.78 over the first two blocks and reaches 0.81–0.82 by the end.
- The KL stays far below the stop limit of 0.3 but is still growing slowly for both roles.
- The update is not always small. Three iterations had a single token moving by more than 10 nats (attacker iteration 32; defender iterations 3 and 28), and attacker iteration 32 had a gradient norm of 17,099 before clipping, against a usual 15. None of them was followed by a drop in the win rate.

### 3.5 Unseen games: `eval_test_v2` (500 games), iteration 30 against the SFT model

Same code path, opponent, temperature and seed for both models. The dev set was evaluated 13 times per run, so this is the cleaner comparison.

| | SFT model | Iteration 30 | Difference | Scenarios only SFT wins / only iteration 30 wins |
| --- | --- | --- | --- | --- |
| Attacker vs `l2_bait`, win rate | 0.402 [0.360, 0.446] | 0.592 [0.548, 0.634] | +19.0 | 55 / 150 (p < 0.001) |
| Defender vs `feint_full`, win rate | 0.718 [0.677, 0.756] | 0.778 [0.740, 0.812] | +6.0 | 61 / 91 (p = 0.018) |
| Attacker `committed` / `deceived` / `lag` / `def_mode` | 0.730 / 0.884 / 0.212 / 0.962 | 0.796 / 0.885 / 0.205 / 0.981 | +6.6 / +0.1 / −0.7 / +1.9 | |
| Defender `lean` | 0.573 | 0.742 | +16.9 | |
| Malformed, attacker / defender | 0.11 % / 0.08 % | 0.12 % / 0.04 % | | |

The p values are from an exact two-sided sign test on the scenarios where the two models differ.

The attacker did not win by stalling: timeouts went from 7 to 0 and the mean game length from 19.3 to 18.0 decision steps.

The test set was not evaluated at iteration 60.

## 4. Tests

- `pytest tests/selfplay`: 41 passed (36 before, plus 5 for the self-play driver's opponent draw, schedule and version pruning).
- Self-play driver smoke run: 8 games per iteration, one iteration per role, one round. The attacker turn, the save as v1, the defender turn against a pool holding v0 and v1, the evaluations and a resume after an interruption all ran. The run directory was deleted afterwards.
- No test covers the three new trainer options directly. They were exercised only by the runs above.

## 5. Gate

The brief's gate reads `eval_dev` after `SANITY_ITERS` = 20 iterations. The table gives that reading and the later ones.

| Condition | Attacker | Defender |
| --- | --- | --- |
| Win rate up by 10 points, intervals not overlapping: dev, iteration 20 | **not met**: +12.5, but [0.387, 0.524] and [0.511, 0.646] overlap | **not met**: +4.0 |
| Same, dev, iteration 30 | met: +16.0, [0.546, 0.680] | **not met**: −0.5 |
| Same, dev, iteration 60 | met: +15.5, [0.541, 0.675] | **not met**: +11.0, but [0.665, 0.787] and [0.783, 0.884] overlap by 0.004 |
| Same, test set, iteration 30 | met: +19.0 | **not met**: +6.0, intervals overlap |
| Belief accuracy not down by more than 5 points (dev, iteration 60) | met: `committed` +6.0, `deceived` −2.0, `lag` −1.7, `def_mode` +2.8 | met: `lean` +16.6 |
| Malformed under 2 % (dev, iteration 60) | met: 0.09 % | met: 0.03 % |
| SFT validation loss not up by more than 10 % (dev, iteration 60) | met: −1.2 % | met: +2.3 % |

Read strictly, at 20 iterations, the gate is not met for either role. The attacker meets it from iteration 30 on and on the test set. The defender improves on every measure but does not reach 10 points with separated intervals.

## 6. Deviations from the brief

| Brief | What these runs did | Why |
| --- | --- | --- |
| Stop after a failed gate until Beichen decides | Continued with test runs | Mia's direction, to find the cause while waiting |
| Accumulate gradients only for memory, at the same effective batch (16 records) | At most 8 optimizer steps per iteration: 140 to 570 records per step | Section 3.2: the number of steps caused the collapse |
| 8 scenarios × 8 games per iteration | 32 × 8 games | With 64 games the attacker did not learn in 30 iterations |
| `lag` trained against scripted defenders (section 15) | `lag` left out of the belief loss | Section 3.2: no gain in accuracy, three times the drift |
| `SANITY_ITERS` = 20 | 60 iterations | To see where each role stops improving |
| The proposed ablations (a) belief weight 0 and (b) no policy-gradient term | Not run; the shuffled-outcome control was run in their place | It answers the same question for the policy-gradient term |

Unchanged: the loss terms and their weights, the learning rate, the credit rule, both clips, the temperature, the opponents, the evaluation sets, the checkpoints, the fp32 reference.

## 7. NOT VERIFIED

- **Seeds.** Every run has one seed. The step-limit result is supported by four separate attacker runs and one defender run, but the size of the gain is from one run per role.
- **Steps and games separately.** 8 steps with 64 games was stable and did not learn; 8 steps with 256 games learned. Whether 256 games would also work with more steps (for example 32) was not tested.
- **The role of each loss term.** No run without the belief term or without the policy-gradient term.
- **Other opponents.** Each trained model was evaluated only against the scripted opponent it trained on. Held-out scripted types, the SFT model of the other role and the other trained model were not tried.
- **The test set at iteration 60.** Only iteration 30 was evaluated there. The 32-bit weights of iteration 30 were overwritten by the resumed run; a bf16 copy is kept as `final_it30_bf16.pt` in each run directory. The numbers of section 3.5 came from a script with the same logic as `selfplay/audit/checkpoint_test.py`, run before it was moved into the repository.
- **The defender's 0.840 at iteration 60.** The four evaluations before it were between 0.770 and 0.800, so part of it may be noise.
- **The shared-credit arm**, and the self-play driver at full size.

## 8. Decisions needed from Beichen

1. **Step limit.** (a) Accept at most 8 optimizer steps per iteration as the trainer's setting. (b) Keep the brief's batch of 16 records and lower the learning rate instead (about 1e-7; not tested). Recommendation: (a). It is the only setting shown to be stable, and it also makes an iteration behave like one policy-gradient step on a large batch.
2. **Games per iteration.** (a) 256 (14.5 minutes per iteration). (b) 64 (4 minutes), which did not learn for the attacker. Recommendation: (a).
3. **`lag`.** (a) Leave it out of the belief loss and keep reporting it. (b) Keep training it. Recommendation: (a). The model writes it at chance before and after training, and its label agrees with the SFT annotation on 68.9 % of steps.
4. **The defender's gate.** (a) Go on to self-play, since the attacker meets the gate and the defender improves by 6 points on unseen games. (b) First run more seeds or a second scripted opponent for the defender. (c) Lower the bar for a role that starts above 0.70. Recommendation: (a), with a second seed of both sanity runs alongside when a GPU is free. The defender starts at 0.72–0.73, so 10 points is a larger share of what is left to gain than for the attacker.
5. **Self-play schedule.** The brief has turns of 20 iterations and 2 rounds, both roles starting from the SFT model. In the sanity runs the attacker needed about 30 iterations and the defender was still gaining at 60. (a) Keep 20 × 2 rounds (40 iterations per role, about 28 hours). (b) 30 × 2 rounds (about 42 hours). Recommendation: (a) for the first run. The times are estimates; games against a neural opponent have not been timed at full size.
6. **Attacker belief labels against neural defenders.** The motion rules for `committed` and `def_mode` did not reach 90 % in Phase 2 and are off, so in self-play the attacker's belief loss acts only in the 20 % of groups that play a scripted defender. (a) Accept this for the first run. (b) Raise the scripted share for attacker turns. Recommendation: (a), and report the attacker's belief accuracy separately for scripted and neural opponents.

## 9. What comes next

Nothing is running. With your answers to section 8:

- Self-play run with `python -m selfplay.rounds --config configs/selfplay/steps8.yaml --name sp1 --S 32 --G 8`. It needs one GPU with about 115 GiB free for one to two days and about 80 GiB of disk. Each turn is evaluated at its start, middle and end on `eval_dev_v2` against the other role's v0, its latest version, and the scripted opponent of this report.
- If you prefer option (b) of decision 4: one more seed per role of the 60-iteration runs, about 15 hours each.
