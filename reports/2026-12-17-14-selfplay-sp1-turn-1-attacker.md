# Self-play run sp1, turn 1: the attacker against the SFT defender

2026-12-17, 14:00 EST · branch `selfplay/mia` · run `sp1`, started from commit `587176a` · brief: `docs/selfplay_rl_brief.md`

**Read this first.** This report was written on 2026-12-17, after the whole run had ended. The session that was to write it at the end of the turn stopped during turn 1; the run itself went on under its supervisor. All numbers are from the run's `metrics.jsonl`, on the dev set (`eval_dev_v2`, 200 games per cell, 95 % Wilson intervals), with one seed. The settings are those of `configs/selfplay/steps8.yaml`, which differ from the brief and are not yet accepted in writing (`reports/2026-12-15-15-selfplay-phase-3-step-limit.md`, section 8). The test-set results of all versions are in the report on the whole run.

## 1. Summary

- **The attacker's win rate against the SFT defender rose from 0.350 to 0.655 in 20 iterations** (+30.5 points, intervals do not overlap).
- Against the scripted `l2_bait` it rose from 0.455 to 0.565 (+11.0 points; the intervals overlap by 0.028). The scripted defenders are 20 % of the training games.
- Stable: KL to the SFT model at most 0.036, malformed outputs at most 0.29 %, SFT validation loss +0.1 %. No stop condition fired.
- Belief accuracy against the scripted defender: `deceived` fell from 0.904 to 0.847 (−5.7 points); the other fields moved by less than 2 points.
- Saved as attacker v1.

## 2. What was done

- Round 1, learner: attacker, iterations 1 to 20. From 2026-12-15 18:07 to 2026-12-16 00:25 EST. Both roles start from the SFT models (v0).
- Each iteration: 32 scenarios × 8 games. About 80 % of the scenario groups play one frozen neural defender from the pool, the rest a scripted defender of the training types.
- The learner was evaluated on the dev set at the start of the turn, every 5 iterations and at the end, against defender v0, `l2_bait`.
- Training time 5.9 hours on GPU 0 (peak 51.6 GiB allocated), evaluations not counted.
- Run directory: `/srv/shared/mkim229/ToM/selfplay/runs/sp1/`. The version saved at the end is `pool/attacker_v1.pt`.

The whole run was started with one command; each turn runs in its own process:

```text
python -m selfplay.rounds --config configs/selfplay/steps8.yaml --name sp1 --rounds 2 --iters 20 --first attacker \
    --S 32 --G 8 --eval-every 5 --seed 0 --resume
```

## 3. Results

**Evaluations on the dev set** (win rate of the attacker):

| Iteration | vs defender v0 | vs scripted `l2_bait` | Malformed (max) | SFT val loss |
| --- | --- | --- | --- | --- |
| 0 | 0.350 [0.287, 0.418] | 0.455 [0.387, 0.524] | 0.16 % | 0.7096 (+0.0 %) |
| 5 | 0.400 [0.335, 0.469] | 0.445 [0.378, 0.514] | 0.27 % | 0.7109 (+0.2 %) |
| 10 | 0.470 [0.402, 0.539] | 0.495 [0.426, 0.564] | 0.06 % | 0.7110 (+0.2 %) |
| 15 | 0.560 [0.491, 0.627] | 0.500 [0.431, 0.569] | 0.14 % | 0.7098 (+0.0 %) |
| 20 | 0.655 [0.587, 0.717] | 0.565 [0.496, 0.632] | 0.26 % | 0.7103 (+0.1 %) |

**Belief accuracy and agreement on the dev set** (against the scripted defender; there are no labels against a model defender):

| Iteration | `committed` | `deceived` | `lag` | `def_mode` | Agreement |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.722 | 0.904 | 0.230 | 0.956 | 0.987 |
| 5 | 0.734 | 0.860 | 0.206 | 0.935 | 0.991 |
| 10 | 0.758 | 0.842 | 0.206 | 0.918 | 0.990 |
| 15 | 0.758 | 0.851 | 0.208 | 0.942 | 0.994 |
| 20 | 0.740 | 0.847 | 0.219 | 0.959 | 0.995 |

**Training games**, in blocks of 5 iterations. Win rate of the attacker by kind of opponent, with the number of games in brackets. "Latest" is the newest defender version at that time, "older" an earlier one.

| Iterations | Neural opponents | vs latest | vs older | vs scripted | KL to SFT (max) | Malformed (max) | Gradient norm | Minutes per iteration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1–5 | v0 ×5 | 0.389 (1040) | – | 0.371 (240) | 0.017 | 0.25 % | 14–18 | 19.9 |
| 6–10 | v0 ×5 | 0.462 (1040) | – | 0.562 (240) | 0.035 | 0.29 % | 17–22 | 16.6 |
| 11–15 | v0 ×5 | 0.510 (1040) | – | 0.487 (240) | 0.028 | 0.16 % | 17–21 | 16.9 |
| 16–20 | v0 ×5 | 0.609 (1040) | – | 0.579 (240) | 0.036 | 0.26 % | 16–26 | 17.0 |

What the tables show:

- The rise against the SFT defender is steady: about 5 to 10 points at every evaluation. The training games show the same (0.389 in the first five iterations, 0.609 in the last five against v0).
- Against `l2_bait` the win rate did not move in the first 5 iterations and was 0.500 at iteration 15; more than half of the rise came in the last 5 iterations.
- In this turn the only neural opponent is defender v0, so "latest" is v0 in every iteration.
- Game length did not change (17.9 decision steps at the start, 19.0 at the end against v0).

## 4. Tests

- Unit tests (`python -m pytest tests/selfplay -q`): 41 passed on 2026-12-17, with the code of this report's commit.
- The run ended every turn with exit code 0 at the first attempt; no restart was needed.

## 5. Gate

The brief has no gate for a single turn. Its stop conditions for self-play (section 9), for this turn:

| Stop condition | Value in this turn | Fired? |
| --- | --- | --- |
| Malformed rate above 5 % in an iteration | highest 0.29 % (iteration 8) | no |
| L_KL above 0.3 | highest 0.036 | no |
| After the turn, win rate against the defender v0 more than 15 points below the SFT attacker | 0.655 against 0.350 (+30.5 points) | no |
| Belief accuracy on the dev set more than 15 points below the SFT attacker | largest drop: `deceived` 0.904 → 0.847 (-5.7 points), against `l2_bait` | no |
| NaN or out-of-memory error | none | no |

`deceived` is the field to watch: −5.7 points is inside the stop limit of 15 but above the 5 points that the Phase 3 gate allows.

## 6. Deviations from the brief

- The settings of `configs/selfplay/steps8.yaml`: at most 8 optimizer steps per iteration, 32 scenarios per iteration where the brief's pilot has 8, and `lag` left out of the attacker's belief loss. The reasons are in `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`.
- Evaluation every 5 iterations and also against the fixed scripted opponent of Phase 3; the brief asks only for an evaluation after the turn against v0 and the latest version.
- Only the split-credit arm was run. The brief's pilot has a shared-credit arm with the same seeds.
- Of the brief's five stop conditions, the driver checks only the KL limit by itself. The others are checked in this report, after the fact.

## 7. NOT VERIFIED

- One seed. Every difference smaller than the Wilson intervals may be noise.
- All numbers are from the dev set. The same scenarios are evaluated every time, so the intervals describe the sampling of games, not of scenarios.
- The evaluation plays the learner in 32-bit; the saved version is 16-bit (bf16). That the two play alike is not checked here.
- Why `deceived` fell. The attacker's belief loss acts only in the scripted groups, about 900 labelled steps per iteration.

## 8. Decisions needed from Beichen

None for this turn. The decisions of the step-limit report (section 8) are still open in writing.

## 9. What comes next

Turn 2: the defender learns from the SFT model against attacker v0 and v1.
