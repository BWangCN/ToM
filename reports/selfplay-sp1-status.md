# Self-play run `sp1`: status

Written by `selfplay/status.py` on 2026-12-16 22:02 EST. This page is overwritten while the run goes on; the reports in this folder hold the conclusions.

Settings: `configs/selfplay/steps8.yaml` (at most 8 optimizer steps per iteration, `lag` left out of the attacker belief loss), 32 scenarios x 8 games per iteration, turns of 20 iterations, 2 rounds, attacker first, evaluation every 5 iterations, seed 0. These settings differ from the brief; see `reports/2026-12-15-15-selfplay-phase-3-step-limit.md`.

## Where the run is

- Iterations done: attacker 40, defender 40.
- Last finished iteration: round 2, defender, iteration 40.
- Versions in the pool: attacker_v0, attacker_v1, attacker_v2, defender_v0, defender_v1, defender_v2.

## Evaluations

Win rate of the learner on the dev set (`eval_dev_v2`), with the 95 % Wilson interval. The change of the SFT validation loss is against the role's first evaluation.

| Round | Learner | Iteration | vs SFT (v0) | vs latest version | vs scripted | Malformed | Belief accuracy | SFT val loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | attacker | 0 | 0.350 [0.287, 0.418] | – | 0.455 [0.387, 0.524] (l2_bait) | 0.16 % | committed 0.722, deceived 0.904, lag 0.230, def_mode 0.956 (vs scripted) | 0.7096 (+0.0 %) |
| 1 | attacker | 5 | 0.400 [0.335, 0.469] | – | 0.445 [0.378, 0.514] (l2_bait) | 0.27 % | committed 0.734, deceived 0.860, lag 0.206, def_mode 0.935 (vs scripted) | 0.7109 (+0.2 %) |
| 1 | attacker | 10 | 0.470 [0.402, 0.539] | – | 0.495 [0.426, 0.564] (l2_bait) | 0.06 % | committed 0.758, deceived 0.842, lag 0.206, def_mode 0.918 (vs scripted) | 0.7110 (+0.2 %) |
| 1 | attacker | 15 | 0.560 [0.491, 0.627] | – | 0.500 [0.431, 0.569] (l2_bait) | 0.14 % | committed 0.758, deceived 0.851, lag 0.208, def_mode 0.942 (vs scripted) | 0.7098 (+0.0 %) |
| 1 | attacker | 20 | 0.655 [0.587, 0.717] | – | 0.565 [0.496, 0.632] (l2_bait) | 0.26 % | committed 0.740, deceived 0.847, lag 0.219, def_mode 0.959 (vs scripted) | 0.7103 (+0.1 %) |
| 1 | defender | 0 | 0.685 [0.618, 0.745] | 0.445 [0.378, 0.514] (v1) | 0.730 [0.665, 0.787] (feint_full) | 0.14 % | lean 0.575 (vs scripted) | 0.5251 (+0.0 %) |
| 1 | defender | 5 | 0.705 [0.638, 0.764] | 0.450 [0.383, 0.519] (v1) | 0.705 [0.638, 0.764] (feint_full) | 0.16 % | lean 0.504 (vs scripted) | 0.5341 (+1.7 %) |
| 1 | defender | 10 | 0.675 [0.607, 0.736] | 0.485 [0.417, 0.554] (v1) | 0.785 [0.723, 0.836] (feint_full) | 0.57 % | lean 0.518 (vs scripted) | 0.5356 (+2.0 %) |
| 1 | defender | 15 | 0.710 [0.644, 0.768] | 0.540 [0.471, 0.608] (v1) | 0.760 [0.696, 0.814] (feint_full) | 0.37 % | lean 0.560 (vs scripted) | 0.5386 (+2.6 %) |
| 1 | defender | 20 | 0.675 [0.607, 0.736] | 0.525 [0.456, 0.593] (v1) | 0.785 [0.723, 0.836] (feint_full) | 0.21 % | lean 0.632 (vs scripted) | 0.5412 (+3.1 %) |
| 2 | attacker | 20 | 0.655 [0.587, 0.717] | 0.505 [0.436, 0.574] (v1) | 0.565 [0.496, 0.632] (l2_bait) | 0.26 % | committed 0.740, deceived 0.847, lag 0.219, def_mode 0.959 (vs scripted) | 0.7103 (+0.1 %) |
| 2 | attacker | 25 | 0.655 [0.587, 0.717] | 0.480 [0.412, 0.549] (v1) | 0.550 [0.481, 0.617] (l2_bait) | 0.16 % | committed 0.760, deceived 0.854, lag 0.210, def_mode 0.859 (vs scripted) | 0.7089 (-0.1 %) |
| 2 | attacker | 30 | 0.610 [0.541, 0.675] | 0.440 [0.373, 0.509] (v1) | 0.560 [0.491, 0.627] (l2_bait) | 0.22 % | committed 0.763, deceived 0.869, lag 0.210, def_mode 0.946 (vs scripted) | 0.7097 (+0.0 %) |
| 2 | attacker | 35 | 0.640 [0.571, 0.703] | 0.495 [0.426, 0.564] (v1) | 0.600 [0.531, 0.665] (l2_bait) | 0.18 % | committed 0.746, deceived 0.846, lag 0.215, def_mode 0.930 (vs scripted) | 0.7075 (-0.3 %) |
| 2 | attacker | 40 | 0.660 [0.592, 0.722] | 0.535 [0.466, 0.603] (v1) | 0.590 [0.521, 0.656] (l2_bait) | 0.17 % | committed 0.746, deceived 0.836, lag 0.221, def_mode 0.963 (vs scripted) | 0.7055 (-0.6 %) |
| 2 | defender | 20 | 0.675 [0.607, 0.736] | 0.460 [0.392, 0.529] (v2) | 0.785 [0.723, 0.836] (feint_full) | 0.21 % | lean 0.632 (vs scripted) | 0.5412 (+3.1 %) |
| 2 | defender | 25 | 0.725 [0.659, 0.782] | 0.475 [0.407, 0.544] (v2) | 0.790 [0.728, 0.841] (feint_full) | 0.17 % | lean 0.621 (vs scripted) | 0.5404 (+2.9 %) |
| 2 | defender | 30 | 0.730 [0.665, 0.787] | 0.460 [0.392, 0.529] (v2) | 0.790 [0.728, 0.841] (feint_full) | 0.12 % | lean 0.644 (vs scripted) | 0.5397 (+2.8 %) |
| 2 | defender | 35 | 0.750 [0.686, 0.805] | 0.510 [0.441, 0.578] (v2) | 0.795 [0.734, 0.845] (feint_full) | 0.08 % | lean 0.624 (vs scripted) | 0.5389 (+2.6 %) |
| 2 | defender | 40 | 0.790 [0.728, 0.841] | 0.515 [0.446, 0.583] (v2) | 0.795 [0.734, 0.845] (feint_full) | 0.17 % | lean 0.639 (vs scripted) | 0.5384 (+2.5 %) |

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
| 1 | attacker | 16 | defender_v0 (latest) | 0.551 | 0.543 | 0.583 | 0.026 | 19.6 | 17 | 0.14 % | 16.3 |
| 1 | attacker | 17 | defender_v0 (latest) | 0.668 | 0.673 | 0.646 | 0.025 | 18.6 | 17 | 0.10 % | 18.2 |
| 1 | attacker | 18 | defender_v0 (latest) | 0.582 | 0.587 | 0.562 | 0.033 | 14.4 | 19 | 0.17 % | 16.7 |
| 1 | attacker | 19 | defender_v0 (latest) | 0.617 | 0.601 | 0.688 | 0.036 | 14.5 | 26 | 0.26 % | 16.5 |
| 1 | attacker | 20 | defender_v0 (latest) | 0.598 | 0.639 | 0.417 | 0.034 | 17.2 | 16 | 0.23 % | 17.3 |
| 1 | defender | 1 | attacker_v0 (older) | 0.672 | 0.668 | 0.688 | 0.002 | 1.8 | 255 | 0.02 % | 21.3 |
| 1 | defender | 2 | attacker_v0 (older) | 0.738 | 0.721 | 0.812 | 0.016 | 7.3 | 107 | 0.02 % | 21.6 |
| 1 | defender | 3 | attacker_v1 (latest) | 0.477 | 0.428 | 0.688 | 0.071 | 31.1 | 36 | 0.02 % | 20.1 |
| 1 | defender | 4 | attacker_v1 (latest) | 0.457 | 0.423 | 0.604 | 0.145 | 45.7 | 31 | 9.19 % | 19.8 |
| 1 | defender | 5 | attacker_v1 (latest) | 0.477 | 0.423 | 0.708 | 0.095 | 21.0 | 25 | 0.24 % | 19.6 |
| 1 | defender | 6 | attacker_v1 (latest) | 0.477 | 0.413 | 0.750 | 0.088 | 23.6 | 26 | 0.06 % | 19.7 |
| 1 | defender | 7 | attacker_v0 (older) | 0.680 | 0.635 | 0.875 | 0.093 | 28.6 | 25 | 0.04 % | 22.0 |
| 1 | defender | 8 | attacker_v1 (latest) | 0.516 | 0.462 | 0.750 | 0.089 | 28.0 | 29 | 0.13 % | 19.8 |
| 1 | defender | 9 | attacker_v1 (latest) | 0.543 | 0.514 | 0.667 | 0.112 | 37.4 | 29 | 0.20 % | 17.7 |
| 1 | defender | 10 | attacker_v1 (latest) | 0.500 | 0.447 | 0.729 | 0.126 | 38.8 | 38 | 0.19 % | 18.6 |
| 1 | defender | 11 | attacker_v1 (latest) | 0.656 | 0.606 | 0.875 | 0.135 | 41.6 | 49 | 0.38 % | 17.3 |
| 1 | defender | 12 | attacker_v0 (older) | 0.734 | 0.726 | 0.771 | 0.118 | 38.0 | 53 | 0.09 % | 21.2 |
| 1 | defender | 13 | attacker_v1 (latest) | 0.676 | 0.659 | 0.750 | 0.093 | 44.2 | 39 | 0.07 % | 16.7 |
| 1 | defender | 14 | attacker_v1 (latest) | 0.664 | 0.639 | 0.771 | 0.129 | 38.9 | 37 | 0.12 % | 18.4 |
| 1 | defender | 15 | attacker_v1 (latest) | 0.578 | 0.524 | 0.812 | 0.145 | 42.7 | 44 | 0.11 % | 17.6 |
| 1 | defender | 16 | attacker_v1 (latest) | 0.586 | 0.524 | 0.854 | 0.127 | 41.1 | 32 | 0.06 % | 20.1 |
| 1 | defender | 17 | attacker_v0 (older) | 0.727 | 0.716 | 0.771 | 0.116 | 41.4 | 38 | 0.10 % | 21.9 |
| 1 | defender | 18 | attacker_v0 (older) | 0.723 | 0.721 | 0.729 | 0.089 | 35.4 | 29 | 0.04 % | 21.8 |
| 1 | defender | 19 | attacker_v1 (latest) | 0.527 | 0.486 | 0.708 | 0.116 | 49.3 | 29 | 0.09 % | 18.4 |
| 1 | defender | 20 | attacker_v0 (older) | 0.719 | 0.716 | 0.729 | 0.136 | 44.6 | 36 | 1.13 % | 22.5 |
| 2 | attacker | 21 | defender_v0 (older) | 0.617 | 0.582 | 0.771 | 0.026 | 11.5 | 16 | 0.17 % | 17.2 |
| 2 | attacker | 22 | defender_v1 (latest) | 0.504 | 0.481 | 0.604 | 0.029 | 12.8 | 19 | 0.21 % | 19.5 |
| 2 | attacker | 23 | defender_v1 (latest) | 0.484 | 0.476 | 0.521 | 0.037 | 15.8 | 20 | 0.17 % | 18.2 |
| 2 | attacker | 24 | defender_v0 (older) | 0.594 | 0.591 | 0.604 | 0.035 | 9.0 | 16 | 0.10 % | 18.5 |
| 2 | attacker | 25 | defender_v1 (latest) | 0.523 | 0.519 | 0.542 | 0.037 | 21.4 | 17 | 0.15 % | 20.6 |
| 2 | attacker | 26 | defender_v1 (latest) | 0.461 | 0.462 | 0.458 | 0.052 | 23.2 | 16 | 0.13 % | 19.7 |
| 2 | attacker | 27 | defender_v1 (latest) | 0.508 | 0.548 | 0.333 | 0.040 | 19.4 | 18 | 0.08 % | 17.6 |
| 2 | attacker | 28 | defender_v0 (older) | 0.586 | 0.611 | 0.479 | 0.038 | 18.4 | 19 | 0.12 % | 17.8 |
| 2 | attacker | 29 | defender_v1 (latest) | 0.469 | 0.486 | 0.396 | 0.052 | 24.7 | 19 | 0.23 % | 17.9 |
| 2 | attacker | 30 | defender_v1 (latest) | 0.496 | 0.505 | 0.458 | 0.043 | 22.4 | 16 | 0.12 % | 17.7 |
| 2 | attacker | 31 | defender_v0 (older) | 0.637 | 0.649 | 0.583 | 0.039 | 9.7 | 18 | 0.19 % | 17.4 |
| 2 | attacker | 32 | defender_v1 (latest) | 0.445 | 0.423 | 0.542 | 0.043 | 22.6 | 19 | 0.21 % | 18.9 |
| 2 | attacker | 33 | defender_v1 (latest) | 0.582 | 0.524 | 0.833 | 0.046 | 24.7 | 18 | 0.09 % | 21.8 |
| 2 | attacker | 34 | defender_v1 (latest) | 0.609 | 0.587 | 0.708 | 0.037 | 7.0 | 16 | 0.17 % | 21.7 |
| 2 | attacker | 35 | defender_v1 (latest) | 0.578 | 0.587 | 0.542 | 0.041 | 11.4 | 17 | 0.21 % | 19.7 |
| 2 | attacker | 36 | defender_v1 (latest) | 0.629 | 0.615 | 0.688 | 0.043 | 7.2 | 14 | 0.21 % | 18.5 |
| 2 | attacker | 37 | defender_v0 (older) | 0.629 | 0.659 | 0.500 | 0.038 | 10.2 | 14 | 0.20 % | 19.2 |
| 2 | attacker | 38 | defender_v0 (older) | 0.680 | 0.668 | 0.729 | 0.033 | 11.1 | 14 | 0.20 % | 18.5 |
| 2 | attacker | 39 | defender_v1 (latest) | 0.492 | 0.481 | 0.542 | 0.039 | 16.1 | 18 | 0.14 % | 18.9 |
| 2 | attacker | 40 | defender_v0 (older) | 0.621 | 0.615 | 0.646 | 0.041 | 19.9 | 16 | 0.14 % | 18.4 |
| 2 | defender | 21 | attacker_v0 (older) | 0.691 | 0.688 | 0.708 | 0.103 | 39.2 | 30 | 0.11 % | 22.6 |
| 2 | defender | 22 | attacker_v0 (older) | 0.738 | 0.707 | 0.875 | 0.098 | 37.7 | 36 | 0.14 % | 19.1 |
| 2 | defender | 23 | attacker_v0 (older) | 0.695 | 0.697 | 0.688 | 0.082 | 34.6 | 29 | 0.20 % | 20.6 |
| 2 | defender | 24 | attacker_v2 (latest) | 0.508 | 0.442 | 0.792 | 0.117 | 43.9 | 31 | 0.24 % | 20.2 |
| 2 | defender | 25 | attacker_v2 (latest) | 0.574 | 0.505 | 0.875 | 0.134 | 38.8 | 27 | 0.08 % | 19.7 |
| 2 | defender | 26 | attacker_v2 (latest) | 0.621 | 0.553 | 0.917 | 0.142 | 44.2 | 29 | 0.02 % | 18.7 |
| 2 | defender | 27 | attacker_v2 (latest) | 0.555 | 0.476 | 0.896 | 0.132 | 42.7 | 34 | 0.04 % | 20.3 |
| 2 | defender | 28 | attacker_v2 (latest) | 0.500 | 0.438 | 0.771 | 0.129 | 43.0 | 32 | 0.04 % | 18.9 |
| 2 | defender | 29 | attacker_v1 (older) | 0.645 | 0.591 | 0.875 | 0.132 | 46.0 | 32 | 0.04 % | 17.1 |
| 2 | defender | 30 | attacker_v2 (latest) | 0.516 | 0.452 | 0.792 | 0.144 | 44.1 | 28 | 0.10 % | 19.9 |
| 2 | defender | 31 | attacker_v2 (latest) | 0.492 | 0.409 | 0.854 | 0.132 | 41.4 | 27 | 0.12 % | 20.4 |
| 2 | defender | 32 | attacker_v2 (latest) | 0.609 | 0.553 | 0.854 | 0.153 | 44.9 | 30 | 0.20 % | 21.7 |
| 2 | defender | 33 | attacker_v2 (latest) | 0.602 | 0.558 | 0.792 | 0.142 | 43.9 | 33 | 0.04 % | 17.5 |
| 2 | defender | 34 | attacker_v1 (older) | 0.609 | 0.591 | 0.688 | 0.139 | 42.0 | 44 | 0.00 % | 19.2 |
| 2 | defender | 35 | attacker_v2 (latest) | 0.629 | 0.558 | 0.938 | 0.145 | 42.9 | 35 | 0.02 % | 16.1 |
| 2 | defender | 36 | attacker_v2 (latest) | 0.562 | 0.505 | 0.812 | 0.139 | 43.2 | 31 | 0.07 % | 17.5 |
| 2 | defender | 37 | attacker_v0 (older) | 0.691 | 0.692 | 0.688 | 0.105 | 43.6 | 43 | 0.07 % | 19.4 |
| 2 | defender | 38 | attacker_v2 (latest) | 0.574 | 0.505 | 0.875 | 0.127 | 43.8 | 39 | 0.07 % | 16.0 |
| 2 | defender | 39 | attacker_v0 (older) | 0.781 | 0.788 | 0.750 | 0.118 | 44.6 | 46 | 0.13 % | 18.6 |
| 2 | defender | 40 | attacker_v2 (latest) | 0.594 | 0.558 | 0.750 | 0.119 | 46.5 | 39 | 0.07 % | 18.5 |
