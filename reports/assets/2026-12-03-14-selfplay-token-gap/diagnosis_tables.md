#### attacker: distance to the SFT target by position in the chunk (1500 validation steps; fraction of top speed)
| prediction | cmd 1 | cmd 2 | cmd 3 | cmd 4 | cmd 5 | cmd 6 | cmd 7 | cmd 8 | cmd 1–2 | cmd 3–8 |
|---|---|---|---|---|---|---|---|---|---|---|
| token, SFT text | 0.127 | 0.157 | 0.202 | 0.253 | 0.302 | 0.346 | 0.383 | 0.410 | 0.142 | 0.316 |
| expert, SFT text | 0.250 | 0.249 | 0.281 | 0.328 | 0.362 | 0.388 | 0.420 | 0.434 | 0.250 | 0.369 |
| token, own greedy text (as run at T 0) | 0.216 | 0.254 | 0.297 | 0.337 | 0.377 | 0.413 | 0.442 | 0.462 | 0.235 | 0.388 |
| expert, same greedy text | 0.311 | 0.326 | 0.360 | 0.380 | 0.415 | 0.428 | 0.446 | 0.460 | 0.319 | 0.415 |
| expert, own sampled text (as run) | 0.309 | 0.328 | 0.357 | 0.390 | 0.416 | 0.432 | 0.444 | 0.459 | 0.318 | 0.416 |
| expert, SFT text, mean of 4 samples | 0.216 | 0.213 | 0.241 | 0.284 | 0.320 | 0.343 | 0.364 | 0.387 | 0.214 | 0.323 |

#### attacker: the two executed commands (clipped as the simulator executes them)
| prediction | mean | median | 90th percentile |
|---|---|---|---|
| token, SFT text | 0.142 | 0.053 | 0.356 |
| expert, SFT text | 0.222 | 0.143 | 0.527 |
| token, own greedy text (as run at T 0) | 0.235 | 0.066 | 0.738 |
| expert, same greedy text | 0.293 | 0.175 | 0.744 |
| expert, own sampled text (as run) | 0.297 | 0.179 | 0.776 |

#### attacker: first command, direction error (degrees) and speed (target mean speed 0.876)
| prediction | mean angle error | median angle error | mean speed | speed minus target |
|---|---|---|---|---|
| token, SFT text | 10.8 | 3.0 | 0.889 | 0.013 |
| expert, SFT text | 18.3 | 8.4 | 0.911 | 0.035 |
| token, own greedy text (as run at T 0) | 16.3 | 3.6 | 0.886 | 0.010 |
| expert, same greedy text | 22.6 | 10.1 | 0.903 | 0.027 |
| expert, own sampled text (as run) | 22.5 | 10.1 | 0.896 | 0.020 |

#### attacker: token chunk against expert chunk, same observation and same text
| text | cmd 1 | cmd 2 | cmd 3 | cmd 4 | cmd 5 | cmd 6 | cmd 7 | cmd 8 |
|---|---|---|---|---|---|---|---|---|
| SFT text | 0.240 | 0.237 | 0.259 | 0.296 | 0.325 | 0.365 | 0.406 | 0.418 |
| own greedy text | 0.233 | 0.237 | 0.268 | 0.291 | 0.341 | 0.369 | 0.412 | 0.434 |
| two expert samples, SFT text | 0.267 | 0.268 | 0.314 | 0.317 | 0.329 | 0.346 | 0.376 | 0.375 |

#### attacker: action tokens after the SFT text against the target tokens (1500 steps)
|  | tok 1 | tok 2 | tok 3 | tok 4 | tok 5 | tok 6 | tok 7 | tok 8 | tok 9 | tok 10 | tok 11 | tok 12 | tok 13 | tok 14 | tok 15 | tok 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact match | 0.12 | 0.21 | 0.11 | 0.20 | 0.10 | 0.18 | 0.09 | 0.17 | 0.09 | 0.16 | 0.08 | 0.15 | 0.07 | 0.13 | 0.06 | 0.12 |
| mean bin error (of 256) | 10.7 | 9.6 | 13.9 | 11.2 | 18.6 | 13.7 | 23.7 | 17.0 | 29.0 | 19.8 | 33.7 | 22.1 | 37.6 | 24.1 | 40.4 | 25.7 |

#### attacker: shape of the chunk
| chunk | share that is one pair repeated 8 times | mean largest bin change inside the chunk (of 256) |
|---|---|---|
| SFT target | 0.178 | 49.6 |
| token path after SFT text | 0.664 | 6.8 |
| token path as run | 0.663 | 6.0 |

Mean distance of the target's command k from its command 1: 0.000, 0.085, 0.159, 0.219, 0.273, 0.322, 0.364, 0.392

#### attacker: executed commands (1–2), mean distance to the target, by the SFT Decision
| Decision | steps | token, SFT text | expert, SFT text | token, own greedy text (as run at T 0) | expert, same greedy text | expert, own sampled text (as run) |
|---|---|---|---|---|---|---|
| CUT | 275 | 0.211 | 0.287 | 0.378 | 0.449 | 0.433 |
| HESITATE | 9 | 0.440 | 0.416 | 0.596 | 0.550 | 0.534 |
| HONEST | 765 | 0.078 | 0.126 | 0.121 | 0.154 | 0.171 |
| JAB | 222 | 0.311 | 0.477 | 0.457 | 0.559 | 0.535 |
| MISDIRECT | 100 | 0.089 | 0.169 | 0.221 | 0.274 | 0.268 |
| WITHHOLD | 129 | 0.105 | 0.242 | 0.209 | 0.325 | 0.356 |

Checks (attacker): {"greedy_text_equals_sft_text": 0.04666666666666667, "greedy_malformed": 0.0, "min_p_traj_start_after_cot_end": 0.9663382172584534, "greedy_decision_equals_sft": 0.7893333333333333}

#### defender: distance to the SFT target by position in the chunk (1500 validation steps; fraction of top speed)
| prediction | cmd 1 | cmd 2 | cmd 3 | cmd 4 | cmd 5 | cmd 6 | cmd 7 | cmd 8 | cmd 1–2 | cmd 3–8 |
|---|---|---|---|---|---|---|---|---|---|---|
| token, SFT text | 0.085 | 0.162 | 0.221 | 0.284 | 0.346 | 0.379 | 0.440 | 0.490 | 0.124 | 0.360 |
| expert, SFT text | 0.197 | 0.219 | 0.240 | 0.278 | 0.305 | 0.348 | 0.395 | 0.438 | 0.208 | 0.334 |
| token, own greedy text (as run at T 0) | 0.244 | 0.265 | 0.299 | 0.338 | 0.390 | 0.430 | 0.480 | 0.523 | 0.255 | 0.410 |
| expert, same greedy text | 0.305 | 0.306 | 0.311 | 0.335 | 0.353 | 0.391 | 0.440 | 0.479 | 0.305 | 0.385 |
| expert, own sampled text (as run) | 0.315 | 0.310 | 0.314 | 0.342 | 0.354 | 0.395 | 0.439 | 0.473 | 0.313 | 0.386 |
| expert, SFT text, mean of 4 samples | 0.177 | 0.194 | 0.210 | 0.245 | 0.267 | 0.304 | 0.342 | 0.379 | 0.186 | 0.291 |

#### defender: the two executed commands (clipped as the simulator executes them)
| prediction | mean | median | 90th percentile |
|---|---|---|---|
| token, SFT text | 0.123 | 0.052 | 0.277 |
| expert, SFT text | 0.194 | 0.120 | 0.431 |
| token, own greedy text (as run at T 0) | 0.255 | 0.101 | 0.710 |
| expert, same greedy text | 0.294 | 0.165 | 0.720 |
| expert, own sampled text (as run) | 0.301 | 0.176 | 0.754 |

#### defender: first command, direction error (degrees) and speed (target mean speed 0.908)
| prediction | mean angle error | median angle error | mean speed | speed minus target |
|---|---|---|---|---|
| token, SFT text | 5.3 | 2.3 | 0.910 | 0.002 |
| expert, SFT text | 12.6 | 6.7 | 0.919 | 0.011 |
| token, own greedy text (as run at T 0) | 16.5 | 4.9 | 0.917 | 0.010 |
| expert, same greedy text | 20.7 | 8.9 | 0.921 | 0.013 |
| expert, own sampled text (as run) | 20.8 | 9.2 | 0.923 | 0.015 |

#### defender: token chunk against expert chunk, same observation and same text
| text | cmd 1 | cmd 2 | cmd 3 | cmd 4 | cmd 5 | cmd 6 | cmd 7 | cmd 8 |
|---|---|---|---|---|---|---|---|---|
| SFT text | 0.188 | 0.206 | 0.236 | 0.278 | 0.324 | 0.369 | 0.417 | 0.469 |
| own greedy text | 0.183 | 0.203 | 0.233 | 0.277 | 0.317 | 0.379 | 0.443 | 0.491 |
| two expert samples, SFT text | 0.183 | 0.196 | 0.219 | 0.250 | 0.279 | 0.323 | 0.363 | 0.393 |

#### defender: action tokens after the SFT text against the target tokens (1500 steps)
|  | tok 1 | tok 2 | tok 3 | tok 4 | tok 5 | tok 6 | tok 7 | tok 8 | tok 9 | tok 10 | tok 11 | tok 12 | tok 13 | tok 14 | tok 15 | tok 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact match | 0.11 | 0.18 | 0.10 | 0.16 | 0.08 | 0.12 | 0.08 | 0.10 | 0.07 | 0.08 | 0.06 | 0.07 | 0.06 | 0.05 | 0.05 | 0.05 |
| mean bin error (of 256) | 7.3 | 6.3 | 11.3 | 13.9 | 15.9 | 18.9 | 21.3 | 24.2 | 26.1 | 29.4 | 30.1 | 31.1 | 36.1 | 35.0 | 41.6 | 37.8 |

#### defender: shape of the chunk
| chunk | share that is one pair repeated 8 times | mean largest bin change inside the chunk (of 256) |
|---|---|---|
| SFT target | 0.025 | 86.5 |
| token path after SFT text | 0.077 | 54.6 |
| token path as run | 0.080 | 54.2 |

Mean distance of the target's command k from its command 1: 0.000, 0.160, 0.292, 0.398, 0.486, 0.562, 0.631, 0.683

#### defender: executed commands (1–2), mean distance to the target, by the SFT Decision
| Decision | steps | token, SFT text | expert, SFT text | token, own greedy text (as run at T 0) | expert, same greedy text | expert, own sampled text (as run) |
|---|---|---|---|---|---|---|
| ENGAGE | 481 | 0.149 | 0.263 | 0.298 | 0.362 | 0.385 |
| GUARD | 1019 | 0.111 | 0.162 | 0.234 | 0.262 | 0.261 |

Checks (defender): {"greedy_text_equals_sft_text": 0.010666666666666666, "greedy_malformed": 0.0, "min_p_traj_start_after_cot_end": 0.983337938785553, "greedy_decision_equals_sft": 0.9006666666666666}

#### Defender on game states, by attacker kind (first executed command; distances in fractions of top speed)
| states from | group | steps | token vs teacher | expert vs teacher | token vs expert cmd 1 | cmd 2 | expert vs expert cmd 1 | speed token / expert / teacher | toward the attacker: token / expert / teacher | Decision = teacher's |
|---|---|---|---|---|---|---|---|---|---|---|
| token games | default | 1072 | 0.693 | 0.694 | 0.183 | 0.200 | 0.150 | 0.92 / 0.91 / 0.97 | 0.49 / 0.48 / 0.65 | 0.89 |
| token games | far_only | 943 | 0.702 | 0.700 | 0.162 | 0.178 | 0.136 | 0.92 / 0.91 / 0.97 | 0.46 / 0.44 / 0.67 | 0.93 |
| token games | feint_full | 1051 | 0.686 | 0.697 | 0.183 | 0.186 | 0.152 | 0.93 / 0.91 / 0.97 | 0.49 / 0.47 / 0.70 | 0.91 |
| token games | honest_only | 784 | 0.700 | 0.705 | 0.166 | 0.194 | 0.152 | 0.91 / 0.89 / 0.97 | 0.43 / 0.41 / 0.63 | 0.93 |
| token games | honest_sprint | 766 | 0.725 | 0.729 | 0.176 | 0.204 | 0.155 | 0.91 / 0.89 / 0.97 | 0.42 / 0.40 / 0.62 | 0.92 |
| token games | near_only | 986 | 0.645 | 0.660 | 0.186 | 0.199 | 0.161 | 0.93 / 0.91 / 0.97 | 0.50 / 0.48 / 0.66 | 0.89 |
| token games | **all** | 5602 | 0.690 | 0.696 | 0.177 | 0.193 | 0.151 | 0.92 / 0.90 / 0.97 | 0.47 / 0.45 / 0.66 | 0.91 |
| expert games | default | 969 | 0.613 | 0.634 | 0.176 | 0.202 | 0.142 | 0.90 / 0.88 / 0.95 | 0.46 / 0.44 / 0.64 | 0.92 |
| expert games | far_only | 897 | 0.672 | 0.681 | 0.165 | 0.188 | 0.147 | 0.87 / 0.86 / 0.95 | 0.42 / 0.40 / 0.63 | 0.95 |
| expert games | feint_full | 971 | 0.664 | 0.671 | 0.184 | 0.191 | 0.161 | 0.88 / 0.87 / 0.96 | 0.43 / 0.41 / 0.65 | 0.94 |
| expert games | honest_only | 704 | 0.675 | 0.691 | 0.153 | 0.175 | 0.134 | 0.89 / 0.87 / 0.95 | 0.40 / 0.38 / 0.60 | 0.95 |
| expert games | honest_sprint | 693 | 0.689 | 0.693 | 0.148 | 0.178 | 0.127 | 0.89 / 0.87 / 0.95 | 0.41 / 0.40 / 0.60 | 0.96 |
| expert games | near_only | 835 | 0.644 | 0.661 | 0.177 | 0.200 | 0.149 | 0.91 / 0.89 / 0.96 | 0.46 / 0.44 / 0.62 | 0.94 |
| expert games | **all** | 5069 | 0.657 | 0.670 | 0.169 | 0.190 | 0.144 | 0.89 / 0.87 / 0.95 | 0.43 / 0.41 / 0.63 | 0.94 |

#### Defender on game states, by the defender's Decision (first executed command; distances in fractions of top speed)
| states from | group | steps | token vs teacher | expert vs teacher | token vs expert cmd 1 | cmd 2 | expert vs expert cmd 1 | speed token / expert / teacher | toward the attacker: token / expert / teacher | Decision = teacher's |
|---|---|---|---|---|---|---|---|---|---|---|
| token games | ENGAGE | 1739 | 0.393 | 0.423 | 0.246 | 0.246 | 0.236 | 1.00 / 0.99 / 0.99 | 0.93 / 0.84 / 0.80 | 0.78 |
| token games | GUARD | 3863 | 0.824 | 0.819 | 0.145 | 0.170 | 0.112 | 0.88 / 0.87 / 0.96 | 0.26 / 0.27 / 0.59 | 0.97 |
| token games | **all** | 5602 | 0.690 | 0.696 | 0.177 | 0.193 | 0.151 | 0.92 / 0.90 / 0.97 | 0.47 / 0.45 / 0.66 | 0.91 |
| expert games | ENGAGE | 1636 | 0.359 | 0.400 | 0.222 | 0.235 | 0.215 | 1.00 / 0.99 / 0.99 | 0.93 / 0.85 / 0.84 | 0.87 |
| expert games | GUARD | 3433 | 0.799 | 0.798 | 0.144 | 0.169 | 0.111 | 0.84 / 0.82 / 0.94 | 0.19 / 0.20 / 0.53 | 0.97 |
| expert games | **all** | 5069 | 0.657 | 0.670 | 0.169 | 0.190 | 0.144 | 0.89 / 0.87 / 0.95 | 0.43 / 0.41 / 0.63 | 0.94 |

#### Defender on game states, by Decision and whether the game was lost (first executed command; distances in fractions of top speed)
| states from | group | steps | token vs teacher | expert vs teacher | token vs expert cmd 1 | cmd 2 | expert vs expert cmd 1 | speed token / expert / teacher | toward the attacker: token / expert / teacher | Decision = teacher's |
|---|---|---|---|---|---|---|---|---|---|---|
| token games | ENGAGE, attacker lost | 1133 | 0.379 | 0.424 | 0.221 | 0.228 | 0.223 | 1.00 / 0.99 / 0.99 | 0.93 / 0.85 / 0.80 | 0.82 |
| token games | ENGAGE, attacker won | 606 | 0.419 | 0.421 | 0.294 | 0.280 | 0.261 | 1.00 / 0.99 / 0.99 | 0.92 / 0.83 / 0.79 | 0.69 |
| token games | GUARD, attacker lost | 2621 | 0.902 | 0.893 | 0.151 | 0.177 | 0.118 | 0.87 / 0.85 / 0.96 | 0.22 / 0.23 / 0.59 | 0.98 |
| token games | GUARD, attacker won | 1242 | 0.660 | 0.663 | 0.132 | 0.154 | 0.100 | 0.92 / 0.90 / 0.97 | 0.36 / 0.36 / 0.60 | 0.95 |
| token games | **all** | 5602 | 0.690 | 0.696 | 0.177 | 0.193 | 0.151 | 0.92 / 0.90 / 0.97 | 0.47 / 0.45 / 0.66 | 0.91 |
| expert games | ENGAGE, attacker lost | 1288 | 0.357 | 0.396 | 0.211 | 0.228 | 0.214 | 1.00 / 0.99 / 0.99 | 0.93 / 0.86 / 0.84 | 0.88 |
| expert games | ENGAGE, attacker won | 348 | 0.368 | 0.416 | 0.260 | 0.260 | 0.221 | 1.00 / 0.99 / 1.00 | 0.92 / 0.83 / 0.85 | 0.83 |
| expert games | GUARD, attacker lost | 2871 | 0.816 | 0.813 | 0.143 | 0.168 | 0.111 | 0.83 / 0.81 / 0.93 | 0.19 / 0.21 / 0.53 | 0.98 |
| expert games | GUARD, attacker won | 562 | 0.716 | 0.725 | 0.147 | 0.176 | 0.109 | 0.87 / 0.86 / 0.96 | 0.19 / 0.19 / 0.51 | 0.92 |
| expert games | **all** | 5069 | 0.657 | 0.670 | 0.169 | 0.190 | 0.144 | 0.89 / 0.87 / 0.95 | 0.43 / 0.41 / 0.63 | 0.94 |

#### Defender on game states, by distance to the attacker (first executed command; distances in fractions of top speed)
| states from | group | steps | token vs teacher | expert vs teacher | token vs expert cmd 1 | cmd 2 | expert vs expert cmd 1 | speed token / expert / teacher | toward the attacker: token / expert / teacher | Decision = teacher's |
|---|---|---|---|---|---|---|---|---|---|---|
| token games | 1 far (over 0.45) | 2234 | 0.926 | 0.916 | 0.143 | 0.138 | 0.096 | 0.91 / 0.88 / 0.98 | 0.14 / 0.16 / 0.59 | 1.00 |
| token games | 2 mid (0.30–0.45) | 1241 | 0.787 | 0.795 | 0.154 | 0.225 | 0.130 | 0.81 / 0.81 / 0.92 | 0.37 / 0.36 / 0.55 | 0.98 |
| token games | 3 inside the engage radius (under 0.30) | 2127 | 0.386 | 0.407 | 0.224 | 0.233 | 0.221 | 1.00 / 0.99 / 0.99 | 0.88 / 0.81 / 0.79 | 0.77 |
| token games | **all** | 5602 | 0.690 | 0.696 | 0.177 | 0.193 | 0.151 | 0.92 / 0.90 / 0.97 | 0.47 / 0.45 / 0.66 | 0.91 |
| expert games | 1 far (over 0.45) | 2159 | 0.846 | 0.840 | 0.132 | 0.133 | 0.091 | 0.87 / 0.84 / 0.96 | 0.14 / 0.14 / 0.53 | 1.00 |
| expert games | 2 mid (0.30–0.45) | 1087 | 0.766 | 0.777 | 0.171 | 0.230 | 0.148 | 0.74 / 0.73 / 0.88 | 0.26 / 0.27 / 0.47 | 0.99 |
| expert games | 3 inside the engage radius (under 0.30) | 1823 | 0.369 | 0.405 | 0.211 | 0.235 | 0.206 | 1.00 / 0.99 / 0.99 | 0.88 / 0.82 / 0.83 | 0.84 |
| expert games | **all** | 5069 | 0.657 | 0.670 | 0.169 | 0.190 | 0.144 | 0.89 / 0.87 / 0.95 | 0.43 / 0.41 / 0.63 | 0.94 |

#### Defender on game states, by third of the game (first executed command; distances in fractions of top speed)
| states from | group | steps | token vs teacher | expert vs teacher | token vs expert cmd 1 | cmd 2 | expert vs expert cmd 1 | speed token / expert / teacher | toward the attacker: token / expert / teacher | Decision = teacher's |
|---|---|---|---|---|---|---|---|---|---|---|
| token games | 1 first | 1990 | 0.900 | 0.899 | 0.149 | 0.154 | 0.112 | 0.93 / 0.91 / 0.98 | 0.19 / 0.20 / 0.54 | 0.99 |
| token games | 2 middle | 1820 | 0.764 | 0.772 | 0.200 | 0.228 | 0.167 | 0.86 / 0.84 / 0.95 | 0.41 / 0.38 / 0.61 | 0.91 |
| token games | 3 last | 1792 | 0.382 | 0.393 | 0.183 | 0.201 | 0.178 | 0.97 / 0.97 / 0.99 | 0.84 / 0.80 / 0.84 | 0.82 |
| token games | **all** | 5602 | 0.690 | 0.696 | 0.177 | 0.193 | 0.151 | 0.92 / 0.90 / 0.97 | 0.47 / 0.45 / 0.66 | 0.91 |
| expert games | 1 first | 1804 | 0.812 | 0.809 | 0.135 | 0.141 | 0.097 | 0.93 / 0.91 / 0.97 | 0.18 / 0.19 / 0.52 | 0.99 |
| expert games | 2 middle | 1625 | 0.769 | 0.787 | 0.177 | 0.216 | 0.152 | 0.79 / 0.76 / 0.91 | 0.31 / 0.29 / 0.52 | 0.93 |
| expert games | 3 last | 1640 | 0.376 | 0.400 | 0.198 | 0.219 | 0.190 | 0.94 / 0.95 / 0.98 | 0.82 / 0.78 / 0.85 | 0.89 |
| expert games | **all** | 5069 | 0.657 | 0.670 | 0.169 | 0.190 | 0.144 | 0.89 / 0.87 / 0.95 | 0.43 / 0.41 / 0.63 | 0.94 |

Checks (states): {"malformed": 0.0003747072599531616, "token_games_identical_output_to_recorded": 0.05194573366654766, "token_games_regenerated_vs_executed_command": {"mean": 0.0391632667973112, "median": 5.886122001991714e-06, "share_below_0.02": 0.7358086397715101}}
