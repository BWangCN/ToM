# Self-play run sp1, turn 3: the attacker against defender v0 and v1

2026-12-17, 14:00 EST · branch `selfplay/mia` · run `sp1`, started from commit `587176a` · brief: `docs/selfplay_rl_brief.md`

**Read this first.** This report was written on 2026-12-17, after the whole run had ended. The session that was to write it at the end of the turn stopped during turn 1; the run itself went on under its supervisor. All numbers are from the run's `metrics.jsonl`, on the dev set (`eval_dev_v2`, 200 games per cell, 95 % Wilson intervals), with one seed. The settings are those of `configs/selfplay/steps8.yaml`, which differ from the brief and are not yet accepted in writing (`reports/2026-12-15-15-selfplay-phase-3-step-limit.md`, section 8). The test-set results of all versions are in the report on the whole run.

## 1. Summary

- **The attacker did not improve in its second turn.** Against defender v1: 0.505 → 0.535 (+3.0 points). Against the SFT defender: 0.655 → 0.660. Against `l2_bait`: 0.565 → 0.590. All three are inside the intervals.
- It did not get worse either: the gains of turn 1 against the SFT defender were kept (0.660 against 0.350 for the SFT attacker).
- Stable: KL at most 0.052, malformed at most 0.23 %, SFT validation loss −0.6 %. No stop condition fired.
- `deceived` against the scripted defender is now 6.8 points below the SFT attacker (0.904 → 0.836). The agreement between Decision and motion against defender v1 fell from 0.992 to 0.970.
- Saved as attacker v2.

## 2. What was done

- Round 2, learner: attacker, iterations 21 to 40. From 2026-12-16 07:51 to 14:52 EST. The attacker continues from v1; the defender pool holds v0 and v1.
- Each iteration: 32 scenarios × 8 games. About 80 % of the scenario groups play one frozen neural defender from the pool, the rest a scripted defender of the training types.
- The learner was evaluated on the dev set at the start of the turn, every 5 iterations and at the end, against defender v0, defender v1, `l2_bait`.
- Training time 6.3 hours on GPU 0 (peak 51.6 GiB allocated), evaluations not counted.
- Run directory: `/srv/shared/mkim229/ToM/selfplay/runs/sp1/`. The version saved at the end is `pool/attacker_v2.pt`.

The whole run was started with one command; each turn runs in its own process:

```text
python -m selfplay.rounds --config configs/selfplay/steps8.yaml --name sp1 --rounds 2 --iters 20 --first attacker \
    --S 32 --G 8 --eval-every 5 --seed 0 --resume
```

## 3. Results

**Evaluations on the dev set** (win rate of the attacker):

| Iteration | vs defender v0 | vs defender v1 | vs scripted `l2_bait` | Malformed (max) | SFT val loss |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.655 [0.587, 0.717] | 0.505 [0.436, 0.574] | 0.565 [0.496, 0.632] | 0.26 % | 0.7103 (+0.1 %) |
| 25 | 0.655 [0.587, 0.717] | 0.480 [0.412, 0.549] | 0.550 [0.481, 0.617] | 0.16 % | 0.7089 (-0.1 %) |
| 30 | 0.610 [0.541, 0.675] | 0.440 [0.373, 0.509] | 0.560 [0.491, 0.627] | 0.22 % | 0.7097 (+0.0 %) |
| 35 | 0.640 [0.571, 0.703] | 0.495 [0.426, 0.564] | 0.600 [0.531, 0.665] | 0.18 % | 0.7075 (-0.3 %) |
| 40 | 0.660 [0.592, 0.722] | 0.535 [0.466, 0.603] | 0.590 [0.521, 0.656] | 0.17 % | 0.7055 (-0.6 %) |

**Belief accuracy and agreement on the dev set** (against the scripted defender; there are no labels against a model defender):

| Iteration | `committed` | `deceived` | `lag` | `def_mode` | Agreement |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.740 | 0.847 | 0.219 | 0.959 | 0.995 |
| 25 | 0.760 | 0.854 | 0.210 | 0.859 | 0.995 |
| 30 | 0.763 | 0.869 | 0.210 | 0.946 | 0.994 |
| 35 | 0.746 | 0.846 | 0.215 | 0.930 | 0.996 |
| 40 | 0.746 | 0.836 | 0.221 | 0.963 | 0.997 |

**Training games**, in blocks of 5 iterations. Win rate of the attacker by kind of opponent, with the number of games in brackets. "Latest" is the newest defender version at that time, "older" an earlier one.

| Iterations | Neural opponents | vs latest | vs older | vs scripted | KL to SFT (max) | Malformed (max) | Gradient norm | Minutes per iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 21–25 | v0 ×2, v1 ×3 | 0.492 (624) | 0.587 (416) | 0.608 (240) | 0.037 | 0.21 % | 16–20 | 18.8 |
| 26–30 | v0 ×1, v1 ×4 | 0.500 (832) | 0.611 (208) | 0.425 (240) | 0.052 | 0.23 % | 16–19 | 18.2 |
| 31–35 | v0 ×1, v1 ×4 | 0.530 (832) | 0.649 (208) | 0.642 (240) | 0.046 | 0.21 % | 16–19 | 19.9 |
| 36–40 | v0 ×3, v1 ×2 | 0.548 (416) | 0.647 (624) | 0.621 (240) | 0.043 | 0.21 % | 14–18 | 18.7 |

What the tables show:

- Against defender v1 the win rate dipped to 0.440 at iteration 30 and came back to 0.535 at iteration 40. With intervals of ±0.07 this is not a trend in either direction.
- In the training games the attacker wins about 0.49 to 0.55 against the latest defender through the whole turn and about 0.59 to 0.65 against the older one.
- `def_mode` dropped to 0.859 at iteration 25 and was back at 0.946 at the next evaluation.
- Games against the model defenders became a little longer (19.0 → 20.2 decision steps against v0).

## 4. Tests

- Unit tests (`python -m pytest tests/selfplay -q`): 41 passed on 2026-12-17, with the code of this report's commit.
- The run ended every turn with exit code 0 at the first attempt; no restart was needed.

## 5. Gate

The brief has no gate for a single turn. Its stop conditions for self-play (section 9), for this turn:

| Stop condition | Value in this turn | Fired? |
| --- | --- | --- |
| Malformed rate above 5 % in an iteration | highest 0.23 % (iteration 29) | no |
| L_KL above 0.3 | highest 0.052 | no |
| After the turn, win rate against the defender v0 more than 15 points below the SFT attacker | 0.660 against 0.350 (+31.0 points) | no |
| Belief accuracy on the dev set more than 15 points below the SFT attacker | largest drop: `deceived` 0.904 → 0.836 (-6.7 points), against `l2_bait` | no |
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
- Whether 20 more iterations against a stronger defender are too few, or whether the attacker has reached what this setup can give. In the Phase 3 sanity run against one scripted defender the attacker also rose mostly within the first 30 iterations.
- Why the agreement rate against defender v1 fell by 2 points in the last five iterations.

## 8. Decisions needed from Beichen

None for this turn.

## 9. What comes next

Turn 4: the defender continues from v1 against attacker v0, v1 and v2.
