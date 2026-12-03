### eval_dev: attacker win rate [95 % Wilson]
| attacker | defender | token-T0 |
|---|---|---|
| sft_att | sft_def | 0.200 [0.150, 0.261] |
| sft_att | l1 | 0.320 [0.259, 0.388] |
| default | sft_def | 0.260 [0.204, 0.325] |

### eval_dev: malformed rate, attacker / defender
| attacker | defender | token-T0 |
|---|---|---|
| sft_att | sft_def | 0.03% / 0.05% |
| sft_att | l1 | 0.00% / – |
| default | sft_def | – / 0.00% |

### eval_dev: mean game length (decision steps)
| attacker | defender | token-T0 |
|---|---|---|
| sft_att | sft_def | 19.3 |
| sft_att | l1 | 17.5 |
| default | sft_def | 19.3 |

### eval_test: attacker win rate [95 % Wilson]
| attacker | defender | expert | token-T0 | token-T0.5 | token-T0.7 | token-T1 | token-T0.7-mask | token-T1-mask |
|---|---|---|---|---|---|---|---|---|
| sft_att | sft_def | 0.244 [0.208, 0.284] | 0.258 [0.222, 0.298] | 0.362 [0.321, 0.405] | 0.334 [0.294, 0.376] | 0.110 [0.085, 0.140] | 0.366 [0.325, 0.409] | 0.270 [0.233, 0.311] |
| sft_att | l1 | 0.336 [0.296, 0.379] | 0.300 [0.261, 0.342] | 0.332 [0.292, 0.374] | 0.330 [0.290, 0.372] | 0.028 [0.017, 0.046] | 0.348 [0.308, 0.391] | 0.240 [0.205, 0.279] |
| sft_att | l2_passive | 0.306 [0.267, 0.348] | 0.278 [0.241, 0.319] | 0.326 [0.286, 0.368] | 0.294 [0.256, 0.335] | 0.016 [0.008, 0.031] |  |  |
| sft_att | l2_bait | 0.338 [0.298, 0.381] | 0.336 [0.296, 0.379] | 0.370 [0.329, 0.413] | 0.342 [0.302, 0.385] | 0.032 [0.020, 0.051] |  |  |
| sft_att | l2_both | 0.350 [0.309, 0.393] | 0.304 [0.265, 0.346] | 0.340 [0.300, 0.383] | 0.332 [0.292, 0.374] | 0.052 [0.036, 0.075] |  |  |
| default | sft_def | 0.172 [0.141, 0.208] | 0.310 [0.271, 0.352] | 0.252 [0.216, 0.292] | 0.286 [0.248, 0.327] | 0.466 [0.423, 0.510] | 0.304 [0.265, 0.346] | 0.360 [0.319, 0.403] |
| feint_full | sft_def | 0.188 [0.156, 0.225] | 0.336 [0.296, 0.379] | 0.312 [0.273, 0.354] | 0.318 [0.279, 0.360] | 0.440 [0.397, 0.484] |  |  |
| far_only | sft_def | 0.146 [0.118, 0.180] | 0.246 [0.210, 0.286] | 0.220 [0.186, 0.258] | 0.206 [0.173, 0.244] | 0.488 [0.444, 0.532] |  |  |
| near_only | sft_def | 0.140 [0.112, 0.173] | 0.270 [0.233, 0.311] | 0.266 [0.229, 0.306] | 0.288 [0.250, 0.329] | 0.404 [0.362, 0.448] |  |  |
| honest_only | sft_def | 0.042 [0.028, 0.063] | 0.076 [0.056, 0.103] | 0.088 [0.066, 0.116] | 0.098 [0.075, 0.127] | 0.348 [0.308, 0.391] |  |  |
| honest_sprint | sft_def | 0.038 [0.024, 0.059] | 0.062 [0.044, 0.087] | 0.094 [0.071, 0.123] | 0.108 [0.084, 0.138] | 0.364 [0.323, 0.407] |  |  |

### eval_test: malformed rate, attacker / defender
| attacker | defender | expert | token-T0 | token-T0.5 | token-T0.7 | token-T1 | token-T0.7-mask | token-T1-mask |
|---|---|---|---|---|---|---|---|---|
| sft_att | sft_def | 0.01% / 0.00% | 0.02% / 0.06% | 0.21% / 0.13% | 2.01% / 0.79% | 39.91% / 22.92% | 0.15% / 0.08% | 4.61% / 2.87% |
| sft_att | l1 | 0.00% / – | 0.03% / – | 0.15% / – | 1.96% / – | 39.48% / – | 0.15% / – | 4.67% / – |
| sft_att | l2_passive | 0.00% / – | 0.03% / – | 0.15% / – | 1.94% / – | 39.34% / – |  |  |
| sft_att | l2_bait | 0.00% / – | 0.02% / – | 0.13% / – | 2.12% / – | 39.18% / – |  |  |
| sft_att | l2_both | 0.00% / – | 0.02% / – | 0.21% / – | 2.11% / – | 39.34% / – |  |  |
| default | sft_def | – / 0.00% | – / 0.02% | – / 0.02% | – / 0.92% | – / 27.24% | – / 0.08% | – / 3.11% |
| feint_full | sft_def | – / 0.00% | – / 0.04% | – / 0.09% | – / 0.77% | – / 27.93% |  |  |
| far_only | sft_def | – / 0.00% | – / 0.05% | – / 0.07% | – / 0.81% | – / 27.60% |  |  |
| near_only | sft_def | – / 0.00% | – / 0.02% | – / 0.07% | – / 1.08% | – / 27.43% |  |  |
| honest_only | sft_def | – / 0.00% | – / 0.01% | – / 0.03% | – / 1.04% | – / 27.17% |  |  |
| honest_sprint | sft_def | – / 0.00% | – / 0.04% | – / 0.03% | – / 0.80% | – / 28.50% |  |  |

### eval_test: mean game length (decision steps)
| attacker | defender | expert | token-T0 | token-T0.5 | token-T0.7 | token-T1 | token-T0.7-mask | token-T1-mask |
|---|---|---|---|---|---|---|---|---|
| sft_att | sft_def | 15.7 | 20.0 | 19.2 | 18.8 | 39.1 | 19.0 | 20.6 |
| sft_att | l1 | 16.9 | 18.7 | 18.8 | 18.9 | 38.3 | 18.8 | 19.6 |
| sft_att | l2_passive | 16.6 | 18.9 | 19.9 | 18.8 | 36.6 |  |  |
| sft_att | l2_bait | 16.7 | 18.8 | 19.7 | 19.5 | 37.3 |  |  |
| sft_att | l2_both | 16.9 | 18.9 | 20.2 | 19.3 | 38.6 |  |  |
| default | sft_def | 15.7 | 18.7 | 16.4 | 16.9 | 19.7 | 17.1 | 18.1 |
| feint_full | sft_def | 16.1 | 19.1 | 17.2 | 17.6 | 19.6 |  |  |
| far_only | sft_def | 14.5 | 16.8 | 14.9 | 14.8 | 17.5 |  |  |
| near_only | sft_def | 14.8 | 17.6 | 16.1 | 16.5 | 18.7 |  |  |
| honest_only | sft_def | 11.8 | 13.8 | 12.2 | 12.3 | 14.3 |  |  |
| honest_sprint | sft_def | 11.8 | 13.6 | 12.2 | 12.3 | 14.3 |  |  |

### eval_test: scripted against scripted, attacker win rate
| attacker | defender | scripted |
|---|---|---|
| default | l1 | 0.300 [0.261, 0.342] |
| default | l2_passive | 0.266 [0.229, 0.306] |
| default | l2_bait | 0.280 [0.242, 0.321] |
| default | l2_both | 0.258 [0.222, 0.298] |
| feint_full | l1 | 0.286 [0.248, 0.327] |
| feint_full | l2_passive | 0.246 [0.210, 0.286] |
| feint_full | l2_bait | 0.282 [0.244, 0.323] |
| feint_full | l2_both | 0.260 [0.223, 0.300] |
| far_only | l1 | 0.224 [0.190, 0.263] |
| far_only | l2_passive | 0.218 [0.184, 0.256] |
| far_only | l2_bait | 0.252 [0.216, 0.292] |
| far_only | l2_both | 0.248 [0.212, 0.288] |
| near_only | l1 | 0.270 [0.233, 0.311] |
| near_only | l2_passive | 0.226 [0.192, 0.265] |
| near_only | l2_bait | 0.270 [0.233, 0.311] |
| near_only | l2_both | 0.238 [0.203, 0.277] |
| honest_only | l1 | 0.060 [0.042, 0.084] |
| honest_only | l2_passive | 0.072 [0.052, 0.098] |
| honest_only | l2_bait | 0.134 [0.107, 0.167] |
| honest_only | l2_both | 0.144 [0.116, 0.177] |
| honest_sprint | l1 | 0.064 [0.046, 0.089] |
| honest_sprint | l2_passive | 0.074 [0.054, 0.100] |
| honest_sprint | l2_bait | 0.132 [0.105, 0.164] |
| honest_sprint | l2_both | 0.140 [0.112, 0.173] |

### test_id_released: attacker win rate [95 % Wilson]
| attacker | defender | expert | token-T0 |
|---|---|---|---|
| sft_att | sft_def | 0.266 [0.231, 0.304] | 0.246 [0.213, 0.284] |
| sft_att | l1 | 0.355 [0.317, 0.396] | 0.293 [0.257, 0.332] |
| default | sft_def | 0.200 [0.169, 0.235] | 0.311 [0.274, 0.350] |

### test_id_released: malformed rate, attacker / defender
| attacker | defender | expert | token-T0 |
|---|---|---|---|
| sft_att | sft_def | 0.00% / 0.00% | 0.01% / 0.07% |
| sft_att | l1 | 0.00% / – | 0.02% / – |
| default | sft_def | – / 0.00% | – / 0.05% |

### test_id_released: mean game length (decision steps)
| attacker | defender | expert | token-T0 |
|---|---|---|---|
| sft_att | sft_def | 16.2 | 19.8 |
| sft_att | l1 | 17.3 | 17.7 |
| default | sft_def | 16.4 | 19.0 |

Run directories: p1-expert-eval_test, p1-expert-test_id_released, p1-scripted-eval_test, p1-token-T0-eval_dev-rep2, p1-token-T0-eval_test, p1-token-T0-test_id_released, p1-token-T0.5-eval_test, p1-token-T0.7-eval_test, p1-token-T0.7-mask-eval_test, p1-token-T1-eval_test, p1-token-T1-mask-eval_test
