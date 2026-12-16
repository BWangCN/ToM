# Self-play run `sp1`: status

Written by `selfplay/status.py` on 2026-12-15 20:01 EST. This page is overwritten while the run goes on; the reports in this folder hold the conclusions.

Settings: `configs/selfplay/steps8.yaml` (at most 8 optimizer steps per iteration, `lag` left out of the attacker belief loss), 32 scenarios x 8 games per iteration, turns of 20 iterations, 2 rounds, attacker first, evaluation every 5 iterations, seed 0. These settings differ from the brief; see `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`.

## Where the run is

- Iterations done: attacker 5, defender 0.
- Last finished iteration: round 1, attacker, iteration 5.
- Versions in the pool: attacker_v0, defender_v0.

## Evaluations

Win rate of the learner on the dev set (`eval_dev_v2`), with the 95 % Wilson interval. The change of the SFT validation loss is against the role's first evaluation.

| Round | Learner | Iteration | vs SFT (v0) | vs latest version | vs scripted | Malformed | Belief accuracy | SFT val loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | attacker | 0 | 0.350 [0.287, 0.418] | – | 0.455 [0.387, 0.524] (l2_bait) | 0.16 % | committed 0.722, deceived 0.904, lag 0.230, def_mode 0.956 (vs scripted) | 0.7096 (+0.0 %) |
| 1 | attacker | 5 | 0.400 [0.335, 0.469] | – | 0.445 [0.378, 0.514] (l2_bait) | 0.27 % | committed 0.734, deceived 0.860, lag 0.206, def_mode 0.935 (vs scripted) | 0.7109 (+0.2 %) |

## Training iterations

Win rates here are from the training games. Their opponents change from one iteration to the next, so the lines are not comparable with each other; the evaluations above are. KL and the largest move of one token are in nats.

| Round | Learner | Iteration | Neural opponent | Win rate, all games | vs neural | vs scripted | KL to SFT | Largest token move | Gradient norm | Malformed | Minutes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | attacker | 1 | defender_v0 (latest) | 0.363 | 0.356 | 0.396 | 0.002 | 0.8 | 16 | 0.14 % | 18.4 |
| 1 | attacker | 2 | defender_v0 (latest) | 0.309 | 0.298 | 0.354 | 0.005 | 3.4 | 14 | 0.19 % | 22.3 |
| 1 | attacker | 3 | defender_v0 (latest) | 0.414 | 0.418 | 0.396 | 0.017 | 7.3 | 15 | 0.25 % | 19.8 |
| 1 | attacker | 4 | defender_v0 (latest) | 0.402 | 0.423 | 0.312 | 0.017 | 8.6 | 18 | 0.19 % | 18.0 |
| 1 | attacker | 5 | defender_v0 (latest) | 0.441 | 0.452 | 0.396 | 0.016 | 7.5 | 16 | 0.14 % | 20.8 |
