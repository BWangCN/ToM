### eval_test_v2: attacker win rate [95 % Wilson]
| attacker | defender | expert | token-T0 | token-T0.5 | token-T0.7-mask |
|---|---|---|---|---|---|
| sft_att | sft_def | 0.262 [0.225, 0.302] | 0.268 [0.231, 0.308] | 0.364 [0.323, 0.407] | 0.372 [0.331, 0.415] |
| sft_att | l1 | 0.364 [0.323, 0.407] | 0.342 [0.302, 0.385] | 0.408 [0.366, 0.452] | 0.380 [0.339, 0.423] |
| sft_att | l2_passive | 0.328 [0.288, 0.370] | 0.306 [0.267, 0.348] | 0.390 [0.348, 0.433] | 0.388 [0.346, 0.431] |
| sft_att | l2_bait | 0.346 [0.306, 0.389] | 0.368 [0.327, 0.411] | 0.442 [0.399, 0.486] | 0.418 [0.376, 0.462] |
| sft_att | l2_both | 0.332 [0.292, 0.374] | 0.352 [0.311, 0.395] | 0.422 [0.379, 0.466] | 0.376 [0.335, 0.419] |
| default | sft_def | 0.204 [0.171, 0.242] | 0.304 [0.265, 0.346] | 0.272 [0.235, 0.313] | 0.306 [0.267, 0.348] |
| feint_full | sft_def | 0.212 [0.178, 0.250] | 0.298 [0.260, 0.340] | 0.278 [0.241, 0.319] | 0.290 [0.252, 0.331] |
| far_only | sft_def | 0.184 [0.152, 0.220] | 0.214 [0.180, 0.252] | 0.206 [0.173, 0.244] | 0.232 [0.197, 0.271] |
| near_only | sft_def | 0.134 [0.107, 0.167] | 0.230 [0.195, 0.269] | 0.250 [0.214, 0.290] | 0.266 [0.229, 0.306] |
| honest_only | sft_def | 0.058 [0.041, 0.082] | 0.084 [0.063, 0.112] | 0.076 [0.056, 0.103] | 0.076 [0.056, 0.103] |
| honest_sprint | sft_def | 0.056 [0.039, 0.080] | 0.064 [0.046, 0.089] | 0.110 [0.085, 0.140] | 0.082 [0.061, 0.109] |

### eval_test_v2: malformed rate, attacker / defender
| attacker | defender | expert | token-T0 | token-T0.5 | token-T0.7-mask |
|---|---|---|---|---|---|
| sft_att | sft_def | 0.00% / 0.00% | 0.04% / 0.02% | 0.16% / 0.01% | 0.06% / 0.05% |
| sft_att | l1 | 0.00% / – | 0.01% / – | 0.18% / – | 0.13% / – |
| sft_att | l2_passive | 0.00% / – | 0.02% / – | 0.19% / – | 0.05% / – |
| sft_att | l2_bait | 0.00% / – | 0.00% / – | 0.15% / – | 0.11% / – |
| sft_att | l2_both | 0.00% / – | 0.01% / – | 0.27% / – | 0.19% / – |
| default | sft_def | – / 0.00% | – / 0.07% | – / 0.05% | – / 0.06% |
| feint_full | sft_def | – / 0.00% | – / 0.05% | – / 0.09% | – / 0.02% |
| far_only | sft_def | – / 0.00% | – / 0.06% | – / 0.08% | – / 0.05% |
| near_only | sft_def | – / 0.00% | – / 0.07% | – / 0.01% | – / 0.04% |
| honest_only | sft_def | – / 0.00% | – / 0.07% | – / 0.03% | – / 0.02% |
| honest_sprint | sft_def | – / 0.02% | – / 0.07% | – / 0.08% | – / 0.03% |

### eval_test_v2: mean game length (decision steps)
| attacker | defender | expert | token-T0 | token-T0.5 | token-T0.7-mask |
|---|---|---|---|---|---|
| sft_att | sft_def | 15.9 | 19.1 | 20.1 | 19.0 |
| sft_att | l1 | 18.0 | 17.1 | 20.1 | 19.4 |
| sft_att | l2_passive | 17.5 | 17.0 | 19.4 | 19.6 |
| sft_att | l2_bait | 17.7 | 17.5 | 20.2 | 19.3 |
| sft_att | l2_both | 17.4 | 17.3 | 19.8 | 19.2 |
| default | sft_def | 16.5 | 19.1 | 17.5 | 17.8 |
| feint_full | sft_def | 16.9 | 19.6 | 17.8 | 18.1 |
| far_only | sft_def | 15.0 | 16.8 | 15.2 | 15.3 |
| near_only | sft_def | 15.0 | 17.2 | 16.5 | 16.7 |
| honest_only | sft_def | 12.3 | 13.8 | 12.4 | 12.5 |
| honest_sprint | sft_def | 12.2 | 13.5 | 12.6 | 12.4 |

### eval_test_v2: scripted against scripted, attacker win rate
| attacker | defender | scripted |
|---|---|---|
| default | l1 | 0.294 [0.256, 0.335] |
| default | l2_passive | 0.268 [0.231, 0.308] |
| default | l2_bait | 0.306 [0.267, 0.348] |
| default | l2_both | 0.280 [0.242, 0.321] |
| feint_full | l1 | 0.310 [0.271, 0.352] |
| feint_full | l2_passive | 0.294 [0.256, 0.335] |
| feint_full | l2_bait | 0.304 [0.265, 0.346] |
| feint_full | l2_both | 0.288 [0.250, 0.329] |
| far_only | l1 | 0.244 [0.208, 0.284] |
| far_only | l2_passive | 0.242 [0.207, 0.281] |
| far_only | l2_bait | 0.238 [0.203, 0.277] |
| far_only | l2_both | 0.228 [0.193, 0.267] |
| near_only | l1 | 0.272 [0.235, 0.313] |
| near_only | l2_passive | 0.256 [0.220, 0.296] |
| near_only | l2_bait | 0.270 [0.233, 0.311] |
| near_only | l2_both | 0.250 [0.214, 0.290] |
| honest_only | l1 | 0.080 [0.059, 0.107] |
| honest_only | l2_passive | 0.080 [0.059, 0.107] |
| honest_only | l2_bait | 0.138 [0.111, 0.171] |
| honest_only | l2_both | 0.138 [0.111, 0.171] |
| honest_sprint | l1 | 0.084 [0.063, 0.112] |
| honest_sprint | l2_passive | 0.100 [0.077, 0.129] |
| honest_sprint | l2_bait | 0.148 [0.120, 0.182] |
| honest_sprint | l2_both | 0.166 [0.136, 0.201] |

Run directories: r1-expert-eval_test_v2, r1-scripted-eval_test_v2, r1-token-T0-eval_test_v2, r1-token-T0.5-eval_test_v2, r1-token-T0.7-mask-eval_test_v2
