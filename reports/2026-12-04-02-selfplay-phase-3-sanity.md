# Self-play RL, Phase 3: sanity runs. Gate failed for both roles

2026-12-04, 02:00 EST · branch `selfplay/mia` · code at commit `2087d8e` · brief: `docs/selfplay_rl_brief.md`

Run directories are under `/srv/shared/mkim229/ToM/selfplay/runs/`. Both runs used `--config configs/selfplay/rerun.yaml`: temperature 0.5 without the mask, split-credit arm, 8 scenarios × 8 games per iteration, minibatch 2 with 8 accumulation steps, learning rate 1e-6 after 2 warm-up iterations, KL weight 0.05, belief weight 1.0, SFT weight 0.5.

## 1. Summary

- **Neither role improved against its fixed scripted opponent. Both got worse.** The attacker's win rate against `l2_bait` went from 0.455 to 0.215 at iteration 15. The defender's win rate against `feint_full` went from 0.730 to 0.620 at iteration 20. In both cases the interval after training lies below the interval before it.
- The defender also broke two other limits at iteration 20: SFT validation loss up 12.9 % (limit 10 %) and malformed outputs 3.2 % (limit 2 %).
- The defender's belief accuracy rose (`lean` 0.575 → 0.62–0.70). The attacker's did not move outside noise.
- The policy moved far from the SFT model: the KL to the reference grew to 0.12–0.14 nats per token for the attacker and 0.22 for the defender, and inside single iterations individual tokens changed their log-probability by 20 to 30 nats.
- I have stopped here, as the brief says. Nothing after the sanity runs was started. Section 6 lists what I would test next and needs your decision.

## 2. What was done

| Run | Command | Directory |
| --- | --- | --- |
| Attacker | `python -m selfplay.train --role attacker --opponent scripted:l2_bait --name sanity-att-l2bait --arm split --eval-every 5` | `sanity-att-l2bait` |
| Defender | `python -m selfplay.train --role defender --opponent scripted:feint_full --name sanity-def-feintfull --arm split --eval-every 5` | `sanity-def-feintfull` |

Evaluation: the 200 `eval_dev_v2` scenarios against the same opponent, before training and every 5 iterations. Trainer checks on the new checkpoints passed beforehand (previous report, section 3.8); `pytest tests/selfplay`: 36 passed.

The attacker run stopped at the end of iteration 19 (of 20) when `/srv/shared` filled up and the checkpoint could not be written. Its last evaluation is the one at iteration 15. I did not resume it, because the result was already clear.

## 3. Results

### 3.1 Evaluation on `eval_dev_v2` (200 games, learner's win rate [95 % Wilson])

**Attacker against scripted `l2_bait`**

| Iteration | Win rate | `committed` | `deceived` | `lag` | `def_mode` | Agreement | Malformed | SFT val loss | Game length (steps) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (SFT) | 0.455 [0.387, 0.524] | 0.722 | 0.904 | 0.230 | 0.956 | 0.987 | 0.16 % | 0.7096 | 19.0 |
| 5 | 0.195 [0.146, 0.255] | 0.711 | 0.875 | 0.213 | 0.981 | 0.992 | 0.19 % | 0.7360 | 42.3 |
| 10 | 0.395 [0.330, 0.464] | 0.703 | 0.845 | 0.279 | 0.974 | 0.978 | 0.35 % | 0.7339 | 17.2 |
| 15 | 0.215 [0.164, 0.277] | 0.774 | 0.881 | 0.220 | 0.979 | 0.979 | 0.21 % | 0.7293 | 26.0 |

**Defender against scripted `feint_full`**

| Iteration | Win rate | `lean` | Agreement | Malformed | SFT val loss | Game length (steps) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (SFT) | 0.730 [0.665, 0.787] | 0.575 | 0.999 | 0.14 % | 0.5251 | 17.4 |
| 5 | 0.635 [0.566, 0.699] | 0.697 | 0.964 | 0.40 % | 0.5744 | 19.9 |
| 10 | 0.575 [0.506, 0.641] | 0.693 | 0.976 | 0.61 % | 0.5826 | 19.8 |
| 15 | 0.610 [0.541, 0.675] | 0.661 | 0.987 | 0.45 % | 0.5825 | 17.9 |
| 20 | 0.620 [0.551, 0.684] | 0.618 | 0.985 | **3.21 %** | 0.5929 | 18.1 |

The attacker's win rate swings by 20 points between evaluations (0.195, 0.395, 0.215), and its games more than double in length at iteration 5. The policy is unstable from one iteration to the next, not drifting steadily.

### 3.2 Training statistics, means over blocks of five iterations

**Attacker** (19 iterations, 8 min per iteration on average, peak 47.6 GiB)

| Iterations | Rollout win rate | KL to reference (nats/token) | Largest token KL | Largest log ratio inside an iteration | Steps with a changed label / labelled |
| --- | --- | --- | --- | --- | --- |
| 0–4 | 0.388 | 0.075 | 60.7 | 21.9 | 5,873 / 7,259 |
| 5–9 | 0.225 | 0.143 | 39.1 | 22.0 | 6,754 / 8,261 |
| 10–14 | 0.234 | 0.133 | 39.3 | 30.5 | 5,558 / 6,687 |
| 15–18 | 0.293 | 0.121 | 34.8 | 29.1 | 6,636 / 8,040 |

**Defender** (20 iterations, 4.5 min per iteration, peak 47.6 GiB)

| Iterations | Rollout win rate | KL to reference (nats/token) | Largest token KL | Largest log ratio inside an iteration | Steps with a changed label / labelled |
| --- | --- | --- | --- | --- | --- |
| 0–4 | 0.688 | 0.084 | 42.0 | 13.6 | 2,334 / 5,724 |
| 5–9 | 0.647 | 0.184 | 47.9 | 27.4 | 1,757 / 5,890 |
| 10–14 | 0.622 | 0.217 | 45.7 | 23.5 | 2,321 / 6,497 |
| 15–19 | 0.672 | 0.222 | 45.7 | 33.1 | 1,692 / 5,679 |

Facts that stand out:

- **The update is too large.** The largest log ratio is the biggest change of any one choice token's log-probability between the start and the end of the same iteration's update (70 to 200 optimizer steps of 16 records each; an iteration holds 1,100 to 3,200 decision steps). In the 8-game check, with 8 optimizer steps, it was 0.57; here it is 14 to 33. The clip at 0.2 does not bound this, because the clipped term only stops pushing a token once its ratio is outside the clip range, and the other loss terms keep moving the weights.
- **The KL term does not hold the policy.** With weight 0.05 the mean KL reached 0.12–0.22 nats per token (stop limit 0.3).
- **About 80 % of the attacker's labelled steps have at least one belief field that differs from what the model wrote**, mostly `lag`, which the SFT model writes at chance level. For the defender it is 30–40 %. The belief cross-entropy acts on all of these at weight 1.0.
- Gradient norm before clipping: 40–120 for the attacker, 90–190 for the defender, clipped to 1.0 at every step.

### 3.3 Gate

| Condition | Attacker | Defender |
| --- | --- | --- |
| Win rate up by 10 points, intervals not overlapping | **fail** (0.455 → 0.215) | **fail** (0.730 → 0.620) |
| Belief accuracy not down by more than 5 points | pass (`deceived` −2.3, `committed` +5.2, `lag` −1.0, `def_mode` +2.3 at iteration 15) | pass (+4.3) |
| Malformed under 2 % | pass (0.21 %) | **fail** (3.21 %) |
| SFT validation loss not up by more than 10 % | pass (+2.8 %) | **fail** (+12.9 %) |

## 4. What I checked for bugs

- Sign of the outcome per role (`selfplay/records.py`): +1 when the learner wins, also for the defender. Correct.
- Credit, clipped term and baseline (`selfplay/losses.py`): match section 8 of the brief; unit tests pass, including the hand-computed group of four games.
- First-minibatch KL 0.0 and log ratio 0.0 on both new checkpoints; reference and opponent weights unchanged by the update.

I found no bug. That is not proof that there is none: the trainer has only been run end to end in these two runs and one 5-iteration trial.

## 5. Possible causes (not tested)

1. **Step size.** AdamW moves every weight by about the learning rate per step whatever the gradient's size, so 1e-6 on all 2 billion weights of the language model can be a large step in output space, and one iteration takes 70 to 200 such steps on the same games. The log ratios of 20–30 nats within one iteration point here.
2. **The belief term dominates.** It has weight 1.0, acts on most steps, and for `lag` (attacker) and `lean` (defender) it pushes against what the SFT model writes with confidence. The decision line now comes after the belief line, so a changed belief changes the decisions that follow.
3. **Weak signal in the policy-gradient term.** 64 games per iteration, with the advantage spread over every step of a game.
4. **The KL weight of 0.05 is too small** to matter next to the other terms.

## 6. Decision needed from Beichen

The brief says to stop when the sanity run does not improve. To find out which term does the damage I propose three short runs per role (10 iterations each, same opponents, about 1 to 1.5 hours per run):

- (a) policy-gradient term + KL + SFT replay, belief weight 0;
- (b) belief term + KL + SFT replay, no policy-gradient term;
- (c) all terms, learning rate 1e-7 (or the same learning rate with one pass limited to 16 optimizer steps per iteration).

If (a) improves and (b) does not, the belief labels are the problem (and `lag` should probably leave the loss). If (c) is stable, the step size is. Please say whether to run these, or what you would change instead.

A second question from the previous report still stands: `lag` agrees with the SFT annotation on 68.9 % of steps and the SFT attacker writes it at chance level. Should it be trained at all?

## 7. Deviations and notes

- The attacker run has 19 iterations and no evaluation at iteration 20 (disk full on `/srv/shared`, a shared volume at 100 %). To free space I deleted the weights of my own trial run `dev-att-l1` (25 GiB; its metrics and log are kept). Each learner checkpoint is 25 GiB (fp32 weights and optimizer state).
- Rollout setting 0.5 without the mask, by the fallback rule (previous report).
- Evaluation uses the 200 scenarios of `eval_dev_v2`.

## 8. NOT VERIFIED

- Which loss term causes the decline (section 5 is conjecture).
- What the defender's malformed outputs at iteration 20 look like (the evaluation games are not stored by the training script).
- Behaviour in the shared-credit arm.
