# Self-play run `sp1`: status

Written by `selfplay/status.py` on 2026-12-15 18:16 EST. This page is overwritten while the run goes on; the reports in this folder hold the conclusions.

Settings: `configs/selfplay/steps8.yaml` (at most 8 optimizer steps per iteration, `lag` left out of the attacker belief loss), 32 scenarios x 8 games per iteration, turns of 20 iterations, 2 rounds, attacker first, evaluation every 5 iterations, seed 0. These settings differ from the brief; see `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`.

## Where the run is

- Iterations done: none.
- Last finished iteration: none.
- Versions in the pool: attacker_v0, defender_v0.

## Evaluations

Win rate of the learner on the dev set (`eval_dev_v2`), with the 95 % Wilson interval. The change of the SFT validation loss is against the role's first evaluation.

| Round | Learner | Iteration | vs SFT (v0) | vs latest version | vs scripted | Malformed | Belief accuracy | SFT val loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | attacker | 0 | 0.350 [0.287, 0.418] | – | 0.455 [0.387, 0.524] (l2_bait) | 0.16 % | committed 0.722, deceived 0.904, lag 0.230, def_mode 0.956 (vs scripted) | 0.7096 (+0.0 %) |

## Training iterations

Win rates here are from the training games. Their opponents change from one iteration to the next, so the lines are not comparable with each other; the evaluations above are. KL and the largest move of one token are in nats.

No training iteration yet.
