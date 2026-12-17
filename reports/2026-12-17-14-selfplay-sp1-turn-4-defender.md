# Self-play run sp1, turn 4: the defender against attacker v0, v1 and v2

2026-12-17, 14:00 EST · branch `selfplay/mia` · run `sp1`, started from commit `587176a` · brief: `docs/selfplay_rl_brief.md`

**Read this first.** This report was written on 2026-12-17, after the whole run had ended. The session that was to write it at the end of the turn stopped during turn 1; the run itself went on under its supervisor. All numbers are from the run's `metrics.jsonl`, on the dev set (`eval_dev_v2`, 200 games per cell, 95 % Wilson intervals), with one seed. The settings are those of `configs/selfplay/steps8.yaml`, which differ from the brief and are not yet accepted in writing (`reports/2026-12-15-15-selfplay-phase-3-step-limit.md`, section 8). The test-set results of all versions are in the report on the whole run.

## 1. Summary

- **Against the SFT attacker the defender's win rate rose from 0.675 to 0.790** (+11.5 points in this turn; +10.5 against the SFT defender's 0.685, where the intervals overlap by 0.017).
- Against the newest attacker v2: 0.460 → 0.515 (+5.5 points, inside the intervals). Against `feint_full` no change (0.785 → 0.795).
- `lean` accuracy against attacker v2 rose from 0.767 to 0.878.
- KL to the SFT model between 0.082 and 0.153 (limit 0.3), malformed at most 0.24 %, SFT validation loss +2.5 %. No stop condition fired in this turn.
- Saved as defender v2. This was the last turn of the run.

## 2. What was done

- Round 2, learner: defender, iterations 21 to 40. From 2026-12-16 14:52 to 22:02 EST. The defender continues from v1; the attacker pool holds v0, v1 and v2.
- Each iteration: 32 scenarios × 8 games. About 80 % of the scenario groups play one frozen neural attacker from the pool, the rest a scripted attacker of the training types.
- The learner was evaluated on the dev set at the start of the turn, every 5 iterations and at the end, against attacker v0, attacker v2, `feint_full`.
- Training time 6.4 hours on GPU 0 (peak 51.6 GiB allocated), evaluations not counted.
- Run directory: `/srv/shared/mkim229/ToM/selfplay/runs/sp1/`. The version saved at the end is `pool/defender_v2.pt`.

The whole run was started with one command; each turn runs in its own process:

```text
python -m selfplay.rounds --config configs/selfplay/steps8.yaml --name sp1 --rounds 2 --iters 20 --first attacker \
    --S 32 --G 8 --eval-every 5 --seed 0 --resume
```

## 3. Results

**Evaluations on the dev set** (win rate of the defender):

| Iteration | vs attacker v0 | vs attacker v2 | vs scripted `feint_full` | Malformed (max) | SFT val loss |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.675 [0.607, 0.736] | 0.460 [0.392, 0.529] | 0.785 [0.723, 0.836] | 0.21 % | 0.5412 (+3.1 %) |
| 25 | 0.725 [0.659, 0.782] | 0.475 [0.407, 0.544] | 0.790 [0.728, 0.841] | 0.17 % | 0.5404 (+2.9 %) |
| 30 | 0.730 [0.665, 0.787] | 0.460 [0.392, 0.529] | 0.790 [0.728, 0.841] | 0.12 % | 0.5397 (+2.8 %) |
| 35 | 0.750 [0.686, 0.805] | 0.510 [0.441, 0.578] | 0.795 [0.734, 0.845] | 0.08 % | 0.5389 (+2.6 %) |
| 40 | 0.790 [0.728, 0.841] | 0.515 [0.446, 0.583] | 0.795 [0.734, 0.845] | 0.17 % | 0.5384 (+2.5 %) |

**Belief accuracy and agreement on the dev set**:

| Iteration | `lean` vs v0 | `lean` vs v2 | `lean` vs `feint_full` | Agreement (min) |
| --- | --- | --- | --- | --- |
| 20 | 0.664 | 0.767 | 0.632 | 0.996 |
| 25 | 0.655 | 0.848 | 0.621 | 0.983 |
| 30 | 0.674 | 0.905 | 0.644 | 0.991 |
| 35 | 0.636 | 0.896 | 0.624 | 0.997 |
| 40 | 0.676 | 0.878 | 0.639 | 0.994 |

**Training games**, in blocks of 5 iterations. Win rate of the defender by kind of opponent, with the number of games in brackets. "Latest" is the newest attacker version at that time, "older" an earlier one.

| Iterations | Neural opponents | vs latest | vs older | vs scripted | KL to SFT (max) | Malformed (max) | Gradient norm | Minutes per iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21–25 | v0 ×3, v2 ×2 | 0.474 (416) | 0.697 (624) | 0.787 (240) | 0.134 | 0.24 % | 27–36 | 20.4 |
| 26–30 | v1 ×1, v2 ×4 | 0.480 (832) | 0.591 (208) | 0.850 (240) | 0.144 | 0.10 % | 28–34 | 19.0 |
| 31–35 | v1 ×1, v2 ×4 | 0.519 (832) | 0.591 (208) | 0.825 (240) | 0.153 | 0.20 % | 27–44 | 19.0 |
| 36–40 | v0 ×2, v2 ×3 | 0.522 (624) | 0.740 (416) | 0.775 (240) | 0.139 | 0.13 % | 31–46 | 18.0 |

What the tables show:

- The rise against the SFT attacker is steady over the turn (0.675, 0.725, 0.730, 0.750, 0.790), although only 5 of the 20 iterations were played against v0.
- Games against the SFT attacker became shorter: 18.8 decision steps at the start of the turn, 14.6 at the end. The defender catches it earlier.
- Against attacker v2 the defender is at about one half, as the defender v1 was against attacker v1 after turn 2.
- The KL to the SFT model is the highest of the run in this turn, about three times the attacker's.

## 4. Tests

- Unit tests (`python -m pytest tests/selfplay -q`): 41 passed on 2026-12-17, with the code of this report's commit.
- The run ended every turn with exit code 0 at the first attempt; no restart was needed.

## 5. Gate

The brief has no gate for a single turn. Its stop conditions for self-play (section 9), for this turn:

| Stop condition | Value in this turn | Fired? |
| --- | --- | --- |
| Malformed rate above 5 % in an iteration | highest 0.24 % (iteration 24) | no |
| L_KL above 0.3 | highest 0.153 | no |
| After the turn, win rate against the attacker v0 more than 15 points below the SFT defender | 0.790 against 0.685 (+10.5 points) | no |
| Belief accuracy on the dev set more than 15 points below the SFT defender | no field dropped: `lean` 0.575 → 0.639 (+6.4 points), against `feint_full` | no |
| NaN or out-of-memory error | none | no |

No stop condition fired in this turn. The turn ran after the malformed stop of turn 2 (see that report).

## 6. Deviations from the brief

- The settings of `configs/selfplay/steps8.yaml`: at most 8 optimizer steps per iteration, 32 scenarios per iteration where the brief's pilot has 8, and `lag` left out of the attacker's belief loss. The reasons are in `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`.
- Evaluation every 5 iterations and also against the fixed scripted opponent of Phase 3; the brief asks only for an evaluation after the turn against v0 and the latest version.
- Only the split-credit arm was run. The brief's pilot has a shared-credit arm with the same seeds.
- Of the brief's five stop conditions, the driver checks only the KL limit by itself. The others are checked in this report, after the fact.

## 7. NOT VERIFIED

- One seed. Every difference smaller than the Wilson intervals may be noise.
- All numbers are from the dev set. The same scenarios are evaluated every time, so the intervals describe the sampling of games, not of scenarios.
- The evaluation plays the learner in 32-bit; the saved version is 16-bit (bf16). That the two play alike is not checked here.
- Whether the defender is still improving. Its curve against the SFT attacker has not flattened at the end of the run.

## 8. Decisions needed from Beichen

None for this turn. The decisions on the whole run are in the report on the whole run.

## 9. What comes next

The evaluation of all versions on the test set and the report on the whole run.
