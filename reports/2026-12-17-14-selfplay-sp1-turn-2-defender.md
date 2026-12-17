# Self-play run sp1, turn 2: the defender against attacker v0 and v1

2026-12-17, 14:00 EST · branch `selfplay/mia` · run `sp1`, started from commit `587176a` · brief: `docs/selfplay_rl_brief.md`

**Read this first.** This report was written on 2026-12-17, after the whole run had ended. The session that was to write it at the end of the turn stopped during turn 1; the run itself went on under its supervisor. All numbers are from the run's `metrics.jsonl`, on the dev set (`eval_dev_v2`, 200 games per cell, 95 % Wilson intervals), with one seed. The settings are those of `configs/selfplay/steps8.yaml`, which differ from the brief and are not yet accepted in writing (`reports/2026-12-15-15-selfplay-phase-3-step-limit.md`, section 8). The test-set results of all versions are in the report on the whole run.

## 1. Summary

- **Against the new attacker v1 the defender's win rate rose from 0.445 to 0.525** (+8.0 points; the intervals overlap). Against the SFT attacker it did not change (0.685 → 0.675), against the scripted `feint_full` it rose from 0.730 to 0.785 (+5.5 points, intervals overlap).
- **A stop condition of the brief fired and the run did not stop.** In iteration 4, 9.19 % of the defender's outputs in the training games were malformed (limit 5 %). The driver does not check this condition. The rate was 0.24 % in the next iteration and at most 1.13 % afterwards.
- The defender moved further from its SFT model than the attacker did: KL up to 0.145 (limit 0.3), SFT validation loss +3.1 %.
- `lean` accuracy rose: 0.395 → 0.783 against attacker v1, 0.575 → 0.632 against `feint_full`.
- Saved as defender v1.

## 2. What was done

- Round 1, learner: defender, iterations 1 to 20. From 2026-12-16 00:25 to 07:51 EST. The defender starts from the SFT model; the attacker pool holds v0 and v1.
- Each iteration: 32 scenarios × 8 games. About 80 % of the scenario groups play one frozen neural attacker from the pool, the rest a scripted attacker of the training types.
- The learner was evaluated on the dev set at the start of the turn, every 5 iterations and at the end, against attacker v0, attacker v1, `feint_full`.
- Training time 6.6 hours on GPU 0 (peak 51.6 GiB allocated), evaluations not counted.
- Run directory: `/srv/shared/mkim229/ToM/selfplay/runs/sp1/`. The version saved at the end is `pool/defender_v1.pt`.

The whole run was started with one command; each turn runs in its own process:

```text
python -m selfplay.rounds --config configs/selfplay/steps8.yaml --name sp1 --rounds 2 --iters 20 --first attacker \
    --S 32 --G 8 --eval-every 5 --seed 0 --resume
```

## 3. Results

**Evaluations on the dev set** (win rate of the defender):

| Iteration | vs attacker v0 | vs attacker v1 | vs scripted `feint_full` | Malformed (max) | SFT val loss |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.685 [0.618, 0.745] | 0.445 [0.378, 0.514] | 0.730 [0.665, 0.787] | 0.14 % | 0.5251 (+0.0 %) |
| 5 | 0.705 [0.638, 0.764] | 0.450 [0.383, 0.519] | 0.705 [0.638, 0.764] | 0.16 % | 0.5341 (+1.7 %) |
| 10 | 0.675 [0.607, 0.736] | 0.485 [0.417, 0.554] | 0.785 [0.723, 0.836] | 0.57 % | 0.5356 (+2.0 %) |
| 15 | 0.710 [0.644, 0.768] | 0.540 [0.471, 0.608] | 0.760 [0.696, 0.814] | 0.37 % | 0.5386 (+2.6 %) |
| 20 | 0.675 [0.607, 0.736] | 0.525 [0.456, 0.593] | 0.785 [0.723, 0.836] | 0.21 % | 0.5412 (+3.1 %) |

**Belief accuracy and agreement on the dev set**:

| Iteration | `lean` vs v0 | `lean` vs v1 | `lean` vs `feint_full` | Agreement (min) |
| --- | --- | --- | --- | --- |
| 0 | 0.614 | 0.395 | 0.575 | 0.999 |
| 5 | 0.526 | 0.550 | 0.504 | 0.998 |
| 10 | 0.546 | 0.760 | 0.518 | 0.993 |
| 15 | 0.599 | 0.822 | 0.560 | 0.993 |
| 20 | 0.664 | 0.783 | 0.632 | 0.996 |

**Training games**, in blocks of 5 iterations. Win rate of the defender by kind of opponent, with the number of games in brackets. "Latest" is the newest attacker version at that time, "older" an earlier one.

| Iterations | Neural opponents | vs latest | vs older | vs scripted | KL to SFT (max) | Malformed (max) | Gradient norm | Minutes per iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1–5 | v0 ×2, v1 ×3 | 0.425 (624) | 0.695 (416) | 0.700 (240) | 0.145 | 9.19 % | 25–255 | 20.5 |
| 6–10 | v0 ×1, v1 ×4 | 0.459 (832) | 0.635 (208) | 0.754 (240) | 0.126 | 0.20 % | 25–38 | 19.6 |
| 11–15 | v0 ×1, v1 ×4 | 0.607 (832) | 0.726 (208) | 0.796 (240) | 0.145 | 0.38 % | 37–53 | 18.2 |
| 16–20 | v0 ×3, v1 ×2 | 0.505 (416) | 0.718 (624) | 0.758 (240) | 0.136 | 1.13 % | 29–38 | 21.0 |

What the tables show:

- The SFT defender wins 0.685 against the SFT attacker but only 0.445 against attacker v1: turn 1 cost the defender 24 points. This turn won back 8 of them.
- The first two iterations happened to draw attacker v0. The first update had a gradient norm of 255, five to ten times the later values (25 to 53), with a belief loss of 2.04. Iterations 3 and 4 were the first against v1; the KL jumped to 0.071 and 0.145, and the malformed spike came in iteration 4.
- `lean` (left, right or undecided) against v1 starts at 0.395, against 0.614 against the SFT attacker: attacker v1 misleads the SFT defender. After the turn the defender is right in 78 % of the steps.
- 39 % of the labelled steps had their `lean` value replaced by the hindsight label in the belief loss, more than in any other turn.

## 4. Tests

- Unit tests (`python -m pytest tests/selfplay -q`): 41 passed on 2026-12-17, with the code of this report's commit.
- The run ended every turn with exit code 0 at the first attempt; no restart was needed.

## 5. Gate

The brief has no gate for a single turn. Its stop conditions for self-play (section 9), for this turn:

| Stop condition | Value in this turn | Fired? |
| --- | --- | --- |
| Malformed rate above 5 % in an iteration | highest 9.19 % (iteration 4) | **yes** |
| L_KL above 0.3 | highest 0.145 | no |
| After the turn, win rate against the attacker v0 more than 15 points below the SFT defender | 0.675 against 0.685 (-1.0 points) | no |
| Belief accuracy on the dev set more than 15 points below the SFT defender | no field dropped: `lean` 0.575 → 0.632 (+5.8 points), against `feint_full` | no |
| NaN or out-of-memory error | none | no |

**The malformed stop condition fired in iteration 4.** By the brief the run should have stopped there and waited for a report. It went on because `selfplay/rounds.py` implements only the KL stop. Everything after iteration 4 of this turn, and turns 3 and 4, therefore ran past a stop condition.

## 6. Deviations from the brief

- The settings of `configs/selfplay/steps8.yaml`: at most 8 optimizer steps per iteration, 32 scenarios per iteration where the brief's pilot has 8, and `lag` left out of the attacker's belief loss. The reasons are in `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`.
- Evaluation every 5 iterations and also against the fixed scripted opponent of Phase 3; the brief asks only for an evaluation after the turn against v0 and the latest version.
- Only the split-credit arm was run. The brief's pilot has a shared-credit arm with the same seeds.
- Of the brief's five stop conditions, the driver checks only the KL limit by itself. The others are checked in this report, after the fact.
- **The run continued after the malformed stop condition fired** (see section 5).

## 7. NOT VERIFIED

- One seed. Every difference smaller than the Wilson intervals may be noise.
- All numbers are from the dev set. The same scenarios are evaluated every time, so the intervals describe the sampling of games, not of scenarios.
- The evaluation plays the learner in 32-bit; the saved version is 16-bit (bf16). That the two play alike is not checked here.
- What the malformed outputs of iteration 4 were. The run keeps the rates, not the texts, so the cause cannot be read from the files. The spike follows the two largest moves away from the SFT model in the run (KL 0.071, then 0.145; largest move of a single token 45.7 nats).
- Whether the large first gradient (255) comes from the `lean` loss against attacker v0 or from something else.

## 8. Decisions needed from Beichen

**Decided by Mia on 2026-12-17: (a).** The account is in section 10 of the report on the whole run (`reports/2026-12-17-16-selfplay-sp1-self-play.md`). You may decide otherwise.

1. **The malformed stop.** (a) Accept the rest of the run as it is, since the rate returned to under 0.3 % in the next iteration and stayed under 1.2 %, and all evaluations stayed under 0.6 %. (b) Treat everything after iteration 4 of this turn as void and rerun from turn 2 with the stop in place. Recommendation: (a) for this sanity run, with the malformed stop now in the driver (added after the run; the two conditions that are checked after a turn are still checked by hand).

## 9. What comes next

Turn 3: the attacker continues from v1 against defender v0 and v1.
