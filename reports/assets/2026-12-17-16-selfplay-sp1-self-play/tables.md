## Cross-play matrix: the attacker's win rate

| Attacker | defender v0 | defender v1 | defender v2 |
| --- | --- | --- | --- |
| v0 | 0.364 [0.323, 0.407] | 0.298 [0.260, 0.340] | 0.286 [0.248, 0.327] |
| v1 | 0.602 [0.558, 0.644] | 0.460 [0.417, 0.504] | 0.332 [0.292, 0.374] |
| v2 | 0.628 [0.585, 0.669] | 0.576 [0.532, 0.619] | 0.384 [0.342, 0.427] |

## Attacker versions, scenario by scenario (the attacker's wins)

| Comparison | Opponent | Win rate, earlier | Win rate, later | Difference | Only earlier won | Only later won | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| attacker v0 → v1 | defender v0 | 0.364 | 0.602 | +23.8 | 60 | 179 | 0.0000 |
| attacker v0 → v1 | defender v1 | 0.298 | 0.460 | +16.2 | 74 | 155 | 0.0000 |
| attacker v0 → v1 | defender v2 | 0.286 | 0.332 | +4.6 | 80 | 103 | 0.1036 |
| attacker v0 → v1 | `l1` | 0.408 | 0.564 | +15.6 | 57 | 135 | 0.0000 |
| attacker v0 → v1 | `l2_passive` | 0.390 | 0.568 | +17.8 | 57 | 146 | 0.0000 |
| attacker v0 → v1 | `l2_bait` | 0.442 | 0.580 | +13.8 | 74 | 143 | 0.0000 |
| attacker v0 → v1 | `l2_both` | 0.422 | 0.548 | +12.6 | 69 | 132 | 0.0000 |
| attacker v1 → v2 | defender v0 | 0.602 | 0.628 | +2.6 | 96 | 109 | 0.4020 |
| attacker v1 → v2 | defender v1 | 0.460 | 0.576 | +11.6 | 90 | 148 | 0.0002 |
| attacker v1 → v2 | defender v2 | 0.332 | 0.384 | +5.2 | 90 | 116 | 0.0813 |
| attacker v1 → v2 | `l1` | 0.564 | 0.612 | +4.8 | 53 | 77 | 0.0433 |
| attacker v1 → v2 | `l2_passive` | 0.568 | 0.640 | +7.2 | 50 | 86 | 0.0026 |
| attacker v1 → v2 | `l2_bait` | 0.580 | 0.620 | +4.0 | 56 | 76 | 0.0978 |
| attacker v1 → v2 | `l2_both` | 0.548 | 0.622 | +7.4 | 47 | 84 | 0.0016 |
| attacker v0 → v2 | defender v0 | 0.364 | 0.628 | +26.4 | 58 | 190 | 0.0000 |
| attacker v0 → v2 | defender v1 | 0.298 | 0.576 | +27.8 | 53 | 192 | 0.0000 |
| attacker v0 → v2 | defender v2 | 0.286 | 0.384 | +9.8 | 75 | 124 | 0.0006 |
| attacker v0 → v2 | `l1` | 0.408 | 0.612 | +20.4 | 50 | 152 | 0.0000 |
| attacker v0 → v2 | `l2_passive` | 0.390 | 0.640 | +25.0 | 45 | 170 | 0.0000 |
| attacker v0 → v2 | `l2_bait` | 0.442 | 0.620 | +17.8 | 58 | 147 | 0.0000 |
| attacker v0 → v2 | `l2_both` | 0.422 | 0.622 | +20.0 | 55 | 155 | 0.0000 |

## Defender versions, scenario by scenario (the defender's wins)

| Comparison | Opponent | Win rate, earlier | Win rate, later | Difference | Only earlier won | Only later won | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| defender v0 → v1 | attacker v0 | 0.636 | 0.702 | +6.6 | 83 | 116 | 0.0231 |
| defender v0 → v1 | attacker v1 | 0.398 | 0.540 | +14.2 | 79 | 150 | 0.0000 |
| defender v0 → v1 | attacker v2 | 0.372 | 0.424 | +5.2 | 98 | 124 | 0.0931 |
| defender v0 → v1 | `near_only` | 0.750 | 0.802 | +5.2 | 65 | 91 | 0.0450 |
| defender v0 → v1 | `feint_full` | 0.722 | 0.786 | +6.4 | 77 | 109 | 0.0228 |
| defender v1 → v2 | attacker v0 | 0.702 | 0.714 | +1.2 | 94 | 100 | 0.7197 |
| defender v1 → v2 | attacker v1 | 0.540 | 0.668 | +12.8 | 80 | 144 | 0.0000 |
| defender v1 → v2 | attacker v2 | 0.424 | 0.616 | +19.2 | 71 | 167 | 0.0000 |
| defender v1 → v2 | `near_only` | 0.802 | 0.790 | -1.2 | 73 | 67 | 0.6728 |
| defender v1 → v2 | `feint_full` | 0.786 | 0.788 | +0.2 | 81 | 82 | 1.0000 |
| defender v0 → v2 | attacker v0 | 0.636 | 0.714 | +7.8 | 77 | 116 | 0.0061 |
| defender v0 → v2 | attacker v1 | 0.398 | 0.668 | +27.0 | 52 | 187 | 0.0000 |
| defender v0 → v2 | attacker v2 | 0.372 | 0.616 | +24.4 | 55 | 177 | 0.0000 |
| defender v0 → v2 | `near_only` | 0.750 | 0.790 | +4.0 | 72 | 92 | 0.1377 |
| defender v0 → v2 | `feint_full` | 0.722 | 0.788 | +6.6 | 67 | 100 | 0.0130 |

## Attacker versions against the scripted defenders: the attacker's win rate

| Attacker | `l1` | `l2_passive` | `l2_bait` | `l2_both` | all four | train (tau, g) | held-out (tau, g) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 0.408 [0.366, 0.452] | 0.390 [0.348, 0.433] | 0.442 [0.399, 0.486] | 0.422 [0.379, 0.466] | 0.415 [0.394, 0.437] | 0.408 [0.384, 0.432] (1572) | 0.444 [0.398, 0.491] (428) |
| v1 | 0.564 [0.520, 0.607] | 0.568 [0.524, 0.611] | 0.580 [0.536, 0.622] | 0.548 [0.504, 0.591] | 0.565 [0.543, 0.587] | 0.539 [0.514, 0.563] (1572) | 0.661 [0.615, 0.704] (428) |
| v2 | 0.612 [0.569, 0.654] | 0.640 [0.597, 0.681] | 0.620 [0.577, 0.661] | 0.622 [0.579, 0.663] | 0.624 [0.602, 0.644] | 0.606 [0.582, 0.630] (1572) | 0.687 [0.641, 0.729] (428) |

## Defender versions against the scripted attackers: the defender's win rate

| Defender | `near_only` | `feint_full` |
| --- | --- | --- |
| v0 | 0.750 [0.710, 0.786] | 0.722 [0.681, 0.759] |
| v1 | 0.802 [0.765, 0.835] | 0.786 [0.748, 0.820] |
| v2 | 0.790 [0.752, 0.823] | 0.788 [0.750, 0.822] |

## Attacker: belief accuracy against the scripted defenders (all four families pooled), agreement and malformed

| Attacker | committed | deceived | lag | def_mode | Agreement vs scripted | Agreement vs defender versions | Malformed (max over cells) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 0.725 | 0.879 | 0.203 | 0.915 | 0.990 | 0.980 | 0.27 % |
| v1 | 0.763 | 0.855 | 0.209 | 0.891 | 0.993 | 0.991 | 0.26 % |
| v2 | 0.742 | 0.840 | 0.208 | 0.895 | 0.993 | 0.982 | 0.18 % |

## Defender: `lean` accuracy by opponent, agreement and malformed

| Defender | vs attacker v0 | vs attacker v1 | vs attacker v2 | vs `near_only` | vs `feint_full` | Agreement (mean) | Malformed (max over cells) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 0.539 | 0.412 | 0.381 | 0.667 | 0.570 | 0.997 | 0.09 % |
| v1 | 0.661 | 0.780 | 0.782 | 0.619 | 0.626 | 0.996 | 0.16 % |
| v2 | 0.691 | 0.862 | 0.878 | 0.607 | 0.655 | 0.993 | 0.09 % |

## Outcomes and game length in the matrix

| Attacker | Defender | Outcomes | Mean length (decision steps) |
| --- | --- | --- | --- |
| v0 | v0 | loss_capture 310, timeout 8, win 182 | 20.1 |
| v0 | v1 | loss_capture 342, loss_decoy 1, timeout 8, win 149 | 20.6 |
| v0 | v2 | loss_capture 351, timeout 6, win 143 | 17.5 |
| v1 | v0 | loss_capture 198, timeout 1, win 301 | 18.9 |
| v1 | v1 | loss_capture 270, win 230 | 18.3 |
| v1 | v2 | loss_capture 334, win 166 | 15.9 |
| v2 | v0 | loss_capture 186, win 314 | 19.2 |
| v2 | v1 | loss_capture 211, timeout 1, win 288 | 20.5 |
| v2 | v2 | loss_capture 305, timeout 3, win 192 | 17.7 |
