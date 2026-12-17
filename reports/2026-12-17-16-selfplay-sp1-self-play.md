# Self-play RL, Phase 4: first self-play run (sp1), with all versions on the test set

2026-12-17, 16:00 EST · branch `selfplay/mia` · run `sp1`, started from commit `587176a` · brief: `docs/selfplay_rl_brief.md`

This report follows `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`. The four turns of the run each have a report of their own (`reports/2026-12-17-14-selfplay-sp1-turn-*.md`); this one covers the whole run and adds the test set. Run directory: `/srv/shared/mkim229/ToM/selfplay/runs/sp1/`.

**Read this first.**

- This is one sanity run of self-play: one seed, the split-credit arm only, 2 rounds. It uses the three changed settings of the step-limit report, whose section 8 has no written answer yet. Mia reports that you said on 2026-12-14 that going on is fine for a sanity check.
- A stop condition of the brief fired in turn 2 and the run did not stop, because the driver did not check it. Mia decided on 2026-12-17 to accept the run as it is. Section 10, at the end, says what happened.

## 1. Summary

- **Both roles improved, and the improvement holds on 500 unseen test games.** Attacker v2 wins 0.628 against the SFT defender, where the SFT attacker wins 0.364 (+26.4 points). Defender v2 wins 0.714 against the SFT attacker, where the SFT defender wins 0.636 (+7.8 points, p = 0.006).
- **Later versions are better against every opponent version; nothing goes in circles.** In the 3 × 3 matrix every later attacker wins more against each defender version, and every later defender wins more against each attacker version. Final against final (0.384 for the attacker) is close to SFT against SFT (0.364).
- **The gains carry over to opponents that were held out.** Attacker against scripted defenders with held-out parameters: 0.444 → 0.687. Defender against the held-out attacker kind `near_only`: 0.750 → 0.790 (p = 0.14), with all of the gain in the first turn.
- **Stable.** KL to the SFT model at most 0.153 (limit 0.3), malformed outputs at most 0.27 % on the test set, SFT validation loss −0.6 % (attacker) and +2.5 % (defender). One training iteration had 9.19 % malformed outputs (section 10).
- **What the defender writes about the attacker got much better** (`lean` against attacker v2: 0.381 → 0.878). The attacker's `deceived` fell by 3.9 points. Not done: the intervention test, the shared-credit arm, a second seed.

## 2. What was done

**The run.** Two rounds of two turns, 20 iterations per turn, attacker first, both roles starting from the SFT models of the rerun (`cr2bf_att_stage1`, `cr2bf_l2def_stage1`). An iteration is 32 scenarios × 8 games; 80 % of the scenario groups play one frozen neural opponent from the pool (the latest version with probability 0.625), 20 % a scripted opponent of the training types. Settings: `configs/selfplay/steps8.yaml` (temperature 0.5 without the mask, split credit, learning rate 1e-6, at most 8 optimizer steps per iteration, `lag` out of the attacker's belief loss).

| Turn | Learner | Starts from | Neural opponents in the pool | Saved as | Time (EST) |
| --- | --- | --- | --- | --- | --- |
| 1 | attacker | SFT (v0) | defender v0 | attacker v1 | 12-15 18:07 – 12-16 00:25 |
| 2 | defender | SFT (v0) | attacker v0, v1 | defender v1 | 12-16 00:25 – 07:51 |
| 3 | attacker | v1 | defender v0, v1 | attacker v2 | 12-16 07:51 – 14:52 |
| 4 | defender | v1 | attacker v0, v1, v2 | defender v2 | 12-16 14:52 – 22:02 |

The run took 27.9 hours on one GPU (25.1 hours of training, 2.8 hours of dev evaluations), in one attempt, with a peak of 51.6 GiB allocated. An iteration takes 16 to 22 minutes; the Phase 3 runs against a scripted opponent took about 15.

**The test-set evaluation.** Every saved version was loaded from the pool and played on `eval_test_v2` (500 scenarios, never used in training or on the dev set), with the same seed for every cell, both sides sampling at temperature 0.5:

- the cross-play matrix: attacker v0, v1, v2 against defender v0, v1, v2 (9 cells);
- every attacker version against the four scripted defender families (12 cells); 107 of the 500 scenarios carry defender parameters (tau, g) that are held out from all training;
- every defender version against the held-out scripted attacker `near_only` and against `feint_full` (6 cells).

It took 2.0 hours on GPU 1. Versions are compared on the same scenarios with an exact McNemar test. There are 36 such comparisons and no correction for their number.

```text
python -m selfplay.rounds --config configs/selfplay/steps8.yaml --name sp1 --rounds 2 --iters 20 --first attacker \
    --S 32 --G 8 --eval-every 5 --seed 0 --resume
python -m selfplay.audit.pool_test --gpu 1 --run sp1 --out /srv/shared/mkim229/ToM/selfplay/runs/sp1/test/pool_test.jsonl
python -m selfplay.audit.pool_report --test <pool_test.jsonl> --metrics <run>/metrics.jsonl \
    --out reports/assets/2026-12-17-16-selfplay-sp1-self-play
```

New code since the last report: `selfplay/status.py` (the status page of a run), `selfplay/audit/pool_test.py` and `selfplay/audit/pool_report.py` (the test-set evaluation and its tables), and the malformed stop in `selfplay/rounds.py`, added after the run.

## 3. Results

All tables of this section are in `reports/assets/2026-12-17-16-selfplay-sp1-self-play/tables.md`, with every comparison.

### 3.1 Cross-play matrix (test set)

The attacker's win rate, 500 games per cell, 95 % Wilson intervals. v0 is the SFT model.

| Attacker | defender v0 | defender v1 | defender v2 |
| --- | --- | --- | --- |
| v0 | 0.364 [0.323, 0.407] | 0.298 [0.260, 0.340] | 0.286 [0.248, 0.327] |
| v1 | 0.602 [0.558, 0.644] | 0.460 [0.417, 0.504] | 0.332 [0.292, 0.374] |
| v2 | 0.628 [0.585, 0.669] | 0.576 [0.532, 0.619] | 0.384 [0.342, 0.427] |

- **Down every column the attacker's win rate rises; along every row it falls.** A later version of either role is never worse than an earlier one against any opponent version.
- **The attacker's first turn is the largest single step**: +23.8 points against the SFT defender (v0 → v1, p < 0.0001).
- **The attacker's second turn helped against the trained defender, not against the SFT defender**: +11.6 points against defender v1 (p = 0.0002), +2.6 against v0 (p = 0.40). On the dev set, with 200 games, this turn looked flat (turn 3 report); the test set shows the gain.
- **The defender's second turn did the same on its side**: +19.2 points against attacker v2 and +12.8 against v1 (both p < 0.0001), +1.2 against the SFT attacker (p = 0.72).
- **The balance between the roles is where it started**: 0.384 for final against final, 0.364 for SFT against SFT.
- The SFT cell (0.364) and the SFT attacker's row against the scripted defenders below are the same numbers as in the Phase 1 rerun report, so this evaluation agrees with the earlier one.

### 3.2 Scripted opponents, with the held-out ones (test set)

The attacker's win rate against the four scripted defender families:

| Attacker | `l1` | `l2_passive` | `l2_bait` | `l2_both` | All four | Train (tau, g), 1572 games | Held-out (tau, g), 428 games |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 0.408 | 0.390 | 0.442 | 0.422 | 0.415 [0.394, 0.437] | 0.408 [0.384, 0.432] | 0.444 [0.398, 0.491] |
| v1 | 0.564 | 0.568 | 0.580 | 0.548 | 0.565 [0.543, 0.587] | 0.539 [0.514, 0.563] | 0.661 [0.615, 0.704] |
| v2 | 0.612 | 0.640 | 0.620 | 0.622 | 0.624 [0.602, 0.644] | 0.606 [0.582, 0.630] | 0.687 [0.641, 0.729] |

The defender's win rate against two scripted attackers:

| Defender | `near_only` (held out) | `feint_full` |
| --- | --- | --- |
| v0 | 0.750 [0.710, 0.786] | 0.722 [0.681, 0.759] |
| v1 | 0.802 [0.765, 0.835] | 0.786 [0.748, 0.820] |
| v2 | 0.790 [0.752, 0.823] | 0.788 [0.750, 0.822] |

- **Attacker: +20.9 points over the four families (0.415 → 0.624), and no less on the held-out parameters** (+24.3 points) than on the training ones (+19.8). Every family gains between 17.8 and 25.0 points (each p < 0.0001).
- **Defender: the first turn gained 5 to 6 points against both scripted attackers** (p = 0.045 and 0.023); **the second turn gained nothing against them** (−1.2 and +0.2). Over both turns: +6.6 against `feint_full` (p = 0.013), +4.0 against the held-out `near_only` (p = 0.14).
- The attacker gains more than the defender, as in Phase 3. The defender starts at 0.72 to 0.75 against scripted attackers and has less to gain.

### 3.3 What the models write (test set)

Attacker, against the scripted defenders (there are no belief labels against a model defender):

| Attacker | `committed` | `deceived` | `lag` | `def_mode` | Decision agrees with motion, vs scripted | vs defender versions | Malformed (highest cell) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 0.725 | 0.879 | 0.203 | 0.915 | 0.990 | 0.980 | 0.27 % |
| v1 | 0.763 | 0.855 | 0.209 | 0.891 | 0.993 | 0.991 | 0.26 % |
| v2 | 0.742 | 0.840 | 0.208 | 0.895 | 0.993 | 0.982 | 0.18 % |

Defender, accuracy of `lean` (its guess of the attacker's true goal: left, right or undecided):

| Defender | vs attacker v0 | vs attacker v1 | vs attacker v2 | vs `near_only` | vs `feint_full` | Decision agrees with motion | Malformed (highest cell) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 0.539 | 0.412 | 0.381 | 0.667 | 0.570 | 0.997 | 0.09 % |
| v1 | 0.661 | 0.780 | 0.782 | 0.619 | 0.626 | 0.996 | 0.16 % |
| v2 | 0.691 | 0.862 | 0.878 | 0.607 | 0.655 | 0.993 | 0.09 % |

- **The trained attackers mislead the SFT defender**: its `lean` is right in 0.539 of the steps against the SFT attacker and in 0.381 against attacker v2.
- **The trained defender reads them**: defender v2 is right in 0.878 of the steps against attacker v2. Its `lean` also improved against the SFT attacker (+15.2 points) and `feint_full` (+8.5), and fell against the held-out `near_only` (−6.0).
- **The attacker's beliefs moved little, and `deceived` fell** by 3.9 points (0.879 → 0.840). `committed` is +1.7, `def_mode` −2.0, and `lag` stays at chance. The attacker's belief loss acts only in the scripted groups, 20 % of its games.
- These tables say how accurate the written beliefs are. They do not say whether the models use them: that is the intervention test, which was not run.

### 3.4 Training curves (dev set)

![Win rate of the learner on the dev set](assets/2026-12-17-16-selfplay-sp1-self-play/dev_curves.png)

The learner on `eval_dev_v2` (200 games per point) against the other role's SFT model, its latest version, and the fixed scripted opponent of Phase 3. The grey line marks the end of the role's first turn. The dashed and dotted lines start low because they are against an opponent that has just been trained.

| | Start | End of first turn | End of second turn |
| --- | --- | --- | --- |
| Attacker vs defender v0 | 0.350 [0.287, 0.418] | 0.655 [0.587, 0.717] | 0.660 [0.592, 0.722] |
| Attacker vs `l2_bait` | 0.455 [0.387, 0.524] | 0.565 [0.496, 0.632] | 0.590 [0.521, 0.656] |
| Defender vs attacker v0 | 0.685 [0.618, 0.745] | 0.675 [0.607, 0.736] | 0.790 [0.728, 0.841] |
| Defender vs `feint_full` | 0.730 [0.665, 0.787] | 0.785 [0.723, 0.836] | 0.795 [0.734, 0.845] |

The dev and test sets agree on the change of each role over the whole run. They differ on when the defender gained against the SFT attacker: after its second turn on the dev set, after its first on the test set. With 200 games a dev point has an interval of about ±7 points, so the dev curves cannot place a gain of 5 to 10 points in a particular turn.

### 3.5 Stability and language

| | Attacker turn 1 | Defender turn 2 | Attacker turn 3 | Defender turn 4 |
| --- | --- | --- | --- | --- |
| KL to the SFT model, highest (nats per token) | 0.036 | 0.145 | 0.052 | 0.153 |
| Malformed in training games, highest iteration | 0.29 % | 9.19 % | 0.23 % | 0.24 % |
| Malformed in dev evaluations, highest | 0.27 % | 0.57 % | 0.26 % | 0.21 % |
| Gradient norm | 14–26 | 25–255 | 14–20 | 27–46 |
| SFT validation loss at the end, against the SFT model | +0.1 % | +3.1 % | −0.6 % | +2.5 % |

The defender moves about three times as far from its SFT model as the attacker. Its belief loss is larger: `lean` has labels in every game, and 22 to 39 % of them differ from what the defender wrote.

## 4. Tests

- Unit tests (`python -m pytest tests/selfplay -q`): 41 passed on 2026-12-17, after the change to `rounds.py`.
- `pool_test.py` was run on 8 scenarios per cell before the full evaluation. It has no unit test.
- Agreement with earlier results: the SFT cells of the test evaluation repeat the Phase 1 rerun numbers (0.364; 0.408, 0.390, 0.442, 0.422).
- The run ended all four turns with exit code 0 at the first attempt.

## 5. Gate

The brief sets no numeric gate for Phase 4. Its stop conditions (section 9) over the whole run:

| Stop condition | Value | Fired? |
| --- | --- | --- |
| Malformed rate above 5 % in an iteration | 9.19 % in iteration 4 of turn 2; at most 1.13 % in the other 79 iterations | **yes, and the run did not stop** (section 10) |
| L_KL above 0.3 | highest 0.153 | no |
| After a turn, win rate against the other role's v0 more than 15 points below the SFT model (dev set) | lowest: defender after turn 2, −1.0 points | no |
| Belief accuracy more than 15 points below the SFT model (dev set) | largest drop: attacker `deceived`, −6.8 points after turn 3 | no |
| NaN or out-of-memory error | none | no |

What the brief's pilot is to deliver, and what this run delivers:

| Pilot deliverable | Status |
| --- | --- |
| Split-credit arm | done, one seed |
| Shared-credit arm with the same seeds | **not run** |
| Every version saved | done (v0, v1, v2 of both roles) |
| Training curves | done for the one arm |

The Phase 5 items (brief section 10): cross-play matrix, held-out opponents and reasoning metrics are done for this arm (sections 3.1 to 3.3), and the SFT validation loss of every version is in section 3.5. The intervention test and the arm comparison are not done. The language canary was not run.

## 6. Deviations from the brief

- **The three settings of the step-limit report**: at most 8 optimizer steps per iteration, 32 scenarios per iteration where the pilot has 8, `lag` out of the attacker's belief loss.
- **The run went on after the malformed stop condition fired** (section 10).
- **One arm.** The pilot has two.
- **The matrix is played in bf16 at temperature 0.5 on both sides**, each version loaded from the pool file. The dev evaluations during training play the learner in 32-bit.
- **Test set `eval_test_v2`**, the balanced set of the rerun, where the brief says `eval_test`.
- **Evaluation during training every 5 iterations**, and also against one fixed scripted opponent.
- **The four turn reports were written after the run**, on 2026-12-17, from the run's metrics. The session that was to write them at each turn's end stopped during turn 1; the run went on under its supervisor script.

## 7. NOT VERIFIED

- **One seed.** How much of each difference is the seed is unknown. The step from v0 to the trained versions is large against the intervals; the differences between turns of 5 points or less are not.
- **Whether the models use what they write.** The intervention test of the brief was not run. The better `lean` of the defender and its better play could be two separate effects.
- **Shared credit.** Nothing here says whether split credit matters.
- **The cause of the 9.19 % malformed iteration.** The run keeps rates, not texts.
- **The attacker's beliefs against model defenders.** There are no labels for them, so the attacker's belief accuracy is known only against scripted defenders.
- **32-bit against bf16.** Dev (32-bit learner) and test (bf16 version) give 0.655 and 0.602 for attacker v1 against the SFT defender, on different scenario sets. The same version in both precisions on the same games was not compared.
- **Whether either role has stopped improving.** Each second turn still gained against the newest opponent. Two rounds do not show where this levels off.
- **The held-out attacker test is one kind** (`near_only`), and the defender's gain against it is not significant (p = 0.14).

## 8. Decisions needed from Beichen

1. **The settings.** The six decisions of the step-limit report (section 8) are still open in writing. This run was made under option (a) of each. With these settings self-play is stable for 80 iterations and both roles improve on unseen games.
2. **What to run next.** (a) The shared-credit arm with the same seed and budget, which the pilot requires (about 28 hours on one GPU). (b) A second seed of the split arm (about 28 hours). (c) Two more rounds from the saved versions, to see where the gains level off (about 28 hours). Recommendation: the intervention test first, since it needs no training (an estimate of a few GPU hours, plus the code, which is not written). Then (a) and (b) side by side if two GPUs are free. Then (c).
3. **The attacker's beliefs.** `deceived` fell by 3.9 points on the test set and by 6.8 on the dev set, and the attacker has belief labels in only 20 % of its games. (a) Leave it for now and watch it. (b) Raise the scripted share in attacker turns (for example to 40 %). (c) Validate motion rules for model defenders, so that all games carry labels. Recommendation: (a) until a second seed shows the drop is real, then (b).
4. **Budget of the full run.** A turn of 20 iterations takes about 7 hours with these settings, so a round is about 14 hours on one GPU. Recommendation: keep 32 × 8 games and turns of 20 iterations, and set the number of rounds after (c) above. The data so far do not support a number.

## 9. What comes next

Nothing is running. Waiting for the decisions above. Meanwhile, without a decision:

- The two stop conditions that are checked after a turn are still not in the driver; they will be added, with a unit test.
- The driver will keep the text of malformed outputs, so that a spike can be examined.
- Disk: the run holds about 80 GiB on `/srv/shared` (two learner checkpoints of 25 GiB, six versions of 5 GiB). `/home` is full again (8 GB free) and should not be used for outputs.

## 10. What happened with the malformed stop condition

**What the brief says.** Section 9 lists five stop conditions for self-play. If one occurs, the run is to stop, keep every file, and a report is to be written. The first is a malformed rate above 5 % in an iteration.

**What happened.** In turn 2 (defender), iteration 4, in the night of 2026-12-16, 9.19 % of the defender's outputs in the training games were malformed: about 430 of 4,692 decision steps. A malformed output is one the parser cannot read (a missing field, too few action tokens); the robot then executes a zero command for that step. The run did not stop.

**Why it did not stop.** `selfplay/rounds.py` checked only the KL limit. The other four conditions were not in the code. Before the start, the driver was checked for the KL stop only, and the missing conditions were not noticed. The driver had been run at toy size before, where none of this shows.

**What surrounded it.** Iterations 3 and 4 were the defender's first games against the trained attacker v1. In these two iterations it made its largest moves away from the SFT model in the whole run:

| Turn 2, iteration | Neural opponent | Malformed | KL to SFT | Largest move of one token (nats) | Gradient norm | Win rate vs the neural opponent |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | attacker v0 | 0.02 % | 0.002 | 1.8 | 255 | 0.668 |
| 2 | attacker v0 | 0.02 % | 0.016 | 7.3 | 107 | 0.721 |
| 3 | attacker v1 | 0.02 % | 0.071 | 31.1 | 36 | 0.428 |
| 4 | attacker v1 | **9.19 %** | 0.145 | 45.7 | 31 | 0.423 |
| 5 | attacker v1 | 0.24 % | 0.095 | 21.0 | 25 | 0.423 |
| 6 | attacker v1 | 0.06 % | 0.088 | 23.6 | 26 | 0.413 |

**What followed.** The rate was 0.24 % in the next iteration and at most 1.13 % in the 36 iterations after it. In every dev evaluation of the run it was at most 0.57 %, and on the test set at most 0.16 % for the defender versions. The condition is there to catch a model whose output format is breaking down; that did not happen.

**What is not known.** What the malformed outputs were, and why they came in one iteration and went away in the next. The texts were not kept and the learner's weights of that iteration were overwritten by the next, so it cannot be reconstructed from the files.

**How it was found.** On 2026-12-17, while the turn reports were written from the run's metrics. The status page showed the number during the run, but nobody was watching it: the session that followed the run had ended during turn 1.

**What was decided.** Mia decided on 2026-12-17 to accept the run as it is. Strictly by the brief, everything after iteration 4 of turn 2 ran past a stop condition, and you may decide otherwise; the alternative is to rerun from turn 2 with the stop in place (about 21 hours).

**What was changed.** The malformed stop is now in the driver (`selfplay.malformed_stop: 0.05` in `configs/selfplay/base.yaml`). The two conditions that are checked after a turn, and keeping the malformed texts, are listed in section 9.
