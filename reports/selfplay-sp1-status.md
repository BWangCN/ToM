# Self-play run `sp1`: status

Written by `selfplay/status.py` on 2026-12-15 22:56 EST. This page is overwritten while the run goes on; the reports in this folder hold the conclusions.

Settings: `configs/selfplay/steps8.yaml` (at most 8 optimizer steps per iteration, `lag` left out of the attacker belief loss), 32 scenarios x 8 games per iteration, turns of 20 iterations, 2 rounds, attacker first, evaluation every 5 iterations, seed 0. These settings differ from the brief; see `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`.

## Where the run is

- Iterations done: attacker 15, defender 0.
- Last finished iteration: round 1, attacker, iteration 15.
- Versions in the pool: attacker_v0, defender_v0.

## Evaluations

Win rate of the learner on the dev set (`eval_dev_v2`), with the 95 % Wilson interval. The change of the SFT validation loss is against the role's first evaluation.

| Round | Learner | Iteration | vs SFT (v0) | vs latest version | vs scripted | Malformed | Belief accuracy | SFT val loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | attacker | 0 | 0.350 [0.287, 0.418] | – | 0.455 [0.387, 0.524] (l2_bait) | 0.16 % | committed 0.722, deceived 0.904, lag 0.230, def_mode 0.956 (vs scripted) | 0.7096 (+0.0 %) |
| 1 | attacker | 5 | 0.400 [0.335, 0.469] | – | 0.445 [0.378, 0.514] (l2_bait) | 0.27 % | committed 0.734, deceived 0.860, lag 0.206, def_mode 0.935 (vs scripted) | 0.7109 (+0.2 %) |
| 1 | attacker | 10 | 0.470 [0.402, 0.539] | – | 0.495 [0.426, 0.564] (l2_bait) | 0.06 % | committed 0.758, deceived 0.842, lag 0.206, def_mode 0.918 (vs scripted) | 0.7110 (+0.2 %) |
| 1 | attacker | 15 | 0.560 [0.491, 0.627] | – | 0.500 [0.431, 0.569] (l2_bait) | 0.14 % | committed 0.758, deceived 0.851, lag 0.208, def_mode 0.942 (vs scripted) | 0.7098 (+0.0 %) |

## Training iterations

Win rates here are from the training games. Their opponents change from one iteration to the next, so the lines are not comparable with each other; the evaluations above are. KL and the largest move of one token are in nats.

| Round | Learner | Iteration | Neural opponent | Win rate, all games | vs neural | vs scripted | KL to SFT | Largest token move | Gradient norm | Malformed | Minutes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | attacker | 1 | defender_v0 (latest) | 0.363 | 0.356 | 0.396 | 0.002 | 0.8 | 16 | 0.14 % | 18.4 |
| 1 | attacker | 2 | defender_v0 (latest) | 0.309 | 0.298 | 0.354 | 0.005 | 3.4 | 14 | 0.19 % | 22.3 |
| 1 | attacker | 3 | defender_v0 (latest) | 0.414 | 0.418 | 0.396 | 0.017 | 7.3 | 15 | 0.25 % | 19.8 |
| 1 | attacker | 4 | defender_v0 (latest) | 0.402 | 0.423 | 0.312 | 0.017 | 8.6 | 18 | 0.19 % | 18.0 |
| 1 | attacker | 5 | defender_v0 (latest) | 0.441 | 0.452 | 0.396 | 0.016 | 7.5 | 16 | 0.14 % | 20.8 |
| 1 | attacker | 6 | defender_v0 (latest) | 0.445 | 0.389 | 0.688 | 0.021 | 9.8 | 19 | 0.09 % | 15.9 |
| 1 | attacker | 7 | defender_v0 (latest) | 0.473 | 0.457 | 0.542 | 0.019 | 11.1 | 20 | 0.18 % | 17.6 |
| 1 | attacker | 8 | defender_v0 (latest) | 0.500 | 0.514 | 0.438 | 0.020 | 9.4 | 17 | 0.29 % | 16.8 |
| 1 | attacker | 9 | defender_v0 (latest) | 0.488 | 0.471 | 0.562 | 0.031 | 16.7 | 17 | 0.07 % | 16.5 |
| 1 | attacker | 10 | defender_v0 (latest) | 0.496 | 0.476 | 0.583 | 0.035 | 22.5 | 22 | 0.16 % | 16.2 |
| 1 | attacker | 11 | defender_v0 (latest) | 0.469 | 0.466 | 0.479 | 0.022 | 6.5 | 21 | 0.16 % | 15.6 |
| 1 | attacker | 12 | defender_v0 (latest) | 0.461 | 0.447 | 0.521 | 0.025 | 17.0 | 20 | 0.16 % | 17.3 |
| 1 | attacker | 13 | defender_v0 (latest) | 0.492 | 0.505 | 0.438 | 0.027 | 15.1 | 20 | 0.11 % | 16.4 |
| 1 | attacker | 14 | defender_v0 (latest) | 0.543 | 0.587 | 0.354 | 0.028 | 11.9 | 18 | 0.04 % | 18.3 |
| 1 | attacker | 15 | defender_v0 (latest) | 0.562 | 0.543 | 0.646 | 0.022 | 10.1 | 17 | 0.15 % | 17.1 |
