# VLA/feint_pi05: pi0.5 fine-tuning on the feint-sim VLA dataset

Spec: `docs/superpowers/specs/2026-10-25-feint-pi05-finetune-design.md`.

```bash
bash VLA/setup_env.sh                      # conda env `lerobot`, feint_sim, pi0.5 weights
PY=~/miniconda3/envs/lerobot/bin/python
PYTHONPATH=VLA $PY -m pytest VLA/tests -q
PYTHONPATH=VLA $PY -m feint_pi05.convert --split train --filter credited      # -> VLA/lerobot_data/feint/pi05_train_credited
bash VLA/feint_pi05/train.sh pi05_credited feint/pi05_train_credited 0 20000  # job, dataset, gpu, steps
PYTHONPATH=VLA $PY -m feint_pi05.evaluate --checkpoint VLA/outputs/pi05_credited/checkpoints/last/pretrained_model \
    --split test_id --n 560 --out VLA/outputs/pi05_credited/eval_test_id.jsonl
PYTHONPATH=VLA $PY -m feint_pi05.report VLA/outputs/*/eval_test_id.jsonl --out VLA/outputs/report_test_id.md
```

Training needs the gated tokenizer `google/paligemma-3b-pt-224`: accept its license on the Hub with the
account behind `hf auth login`.

## feint_cr2 (Cosmos-Reason2 reasoning VLA, Alpamayo-style)

Spec: `docs/superpowers/specs/2026-10-26-feint-cosmos-reason2-vla-design.md`. Backbone `nvidia/Cosmos-Reason2-2B`
(gated; accept on the Hub first), model code from `alpamayo1_5` (pinned commit in `feint_cr2/paths.py`).

```bash
bash VLA/feint_cr2/setup_env.sh                       # conda env `cosmos`, deps, backbone -> VLA/checkpoints/Cosmos-Reason2-2B
PY=~/miniconda3/envs/cosmos/bin/python
PYTHONPATH=VLA $PY -m pytest VLA/tests/test_cr2_*.py VLA/tests/test_coc.py -q
PYTHONPATH=VLA $PY -m feint_cr2.data build-cache --split train --filter credited     # -> VLA/cr2_data/train_credited (tokens only)
PYTHONPATH=VLA $PY -m feint_cr2.data build-cache --split val --filter all
# stage 1: VLM SFT on reasoning text + discrete action tokens
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_cr2.train --stage 1 --data VLA/cr2_data/train_credited \
    --val VLA/cr2_data/val_all --out VLA/outputs/cr2_stage1_credited
# stage 2: frozen VLM, flow-matching action expert on the KV cache
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=VLA $PY -m feint_cr2.train --stage 2 --init VLA/outputs/cr2_stage1_credited/final \
    --data VLA/cr2_data/train_credited --val VLA/cr2_data/val_all --out VLA/outputs/cr2_stage2_credited
# language metrics (greedy reasoning on val) and closed-loop evaluation (reuses feint_pi05.evaluate / report)
PYTHONPATH=VLA $PY -m feint_cr2.metrics --checkpoint VLA/outputs/cr2_stage1_credited/final --val VLA/cr2_data/val_all \
    --n 1000 --out VLA/outputs/cr2_stage1_credited/metrics_val.json
PYTHONPATH=VLA $PY -c "from feint_cr2.policy import load_policy; from feint_pi05.evaluate import run, write_jsonl; \
    p = load_policy('VLA/outputs/cr2_stage2_credited/final'); rows = run(p.act, 'test_id', 560, label='cr2', reset_fn=p.reset); \
    write_jsonl(rows, 'VLA/outputs/cr2_stage2_credited/eval_test_id_final.jsonl')"
```

Example assistant turn the VLM learns (user turn = image + instruction + `State: x y theta v omega`):

```
<|cot_start|>Decision: CUT right
Defender: left, not deceived, lag ~5, GUARD, cut unsafe
Because: We are close now, so the far game is over. ...<|cot_end|><|traj_future_start|><i202><i231>...<i200><i232><|traj_future_end|>
```

### Results (2026-11-02): Cosmos-Reason2-2B + Alpamayo-style expert, trained on train/credited

Closed loop, re-query every 2 steps (`n_action_steps=2`), sampling temperature 0.6 for the reasoning text.

| policy | test_id (560) | test_ood (240) |
|---|---|---|
| honest sprint | 0.089 | 0.171 |
| rule-based expert (data generator) | 0.311 | n/a |
| pi0.5 full fine-tune, credited, 12k steps (`VLA/outputs/pi05_credited`) | **0.448** | 0.496 |
| CR2 stage 2, 3 epochs (`VLA/outputs/cr2_stage2_credited/final`) | 0.325 | **0.546** |
| **CR2 stage 2, 12 epochs** (`VLA/outputs/cr2_stage2_credited_long/final`) | 0.355 | 0.521 |

By defender reaction lag tau on test_id: CR2 3-epoch 0.18 / 0.31 / 0.32 / 0.48, 12-epoch 0.23 / 0.31 / 0.36 / 0.51 for tau 1 / 2 / 4 / 5 (pi0.5: 0.38 / 0.35 / 0.46 / 0.61).
By athleticism rho: CR2 3-epoch 0.43 / 0.35 / 0.31 / 0.24, 12-epoch 0.44 / 0.37 / 0.34 / 0.29 for rho 0.8 / 0.95 / 1.1 / 1.25 (pi0.5: 0.59 / 0.53 / 0.40 / 0.31).
Full tables: `VLA/outputs/report_cr2_test_id.md`, `VLA/outputs/report_cr2_test_ood.md`, `VLA/outputs/report_cr2_long_test_id.md`, `VLA/outputs/report_cr2_long_test_ood.md`. No NaN actions and no generation
without the `<|traj_future_start|>` marker in 800 episodes. About 12.5 s per episode on one H200 (VLM reasoning + 10 Euler steps per query).

### Zero-shot walls (`VLA/feint_gaps/`)

`feint_gaps.env.GapsEnv` ports the human study's `gaps` layout (two wall segments at y=0.55 spanning x 0.24-0.43 and
0.57-0.76, central opening and open sides; robots slide along them) onto the same test_id setups. No re-training; the
policies only see the gray bars.

| policy | open test_id | walls test_id |
|---|---|---|
| honest sprint | 0.089 | 0.009 (186 timeouts) |
| pi0.5 credited 12k | 0.448 | 0.298 |
| CR2 stage 2 (3 epochs) | 0.325 | 0.284 |

The honest sprint hits a segment head-on and stays stuck; both learned policies steer around the segments without
re-training, pi0.5 -15 points, CR2 -4 points. Report: `VLA/outputs/report_gaps_test_id.md`.

```bash
PYTHONPATH=VLA $PY -m feint_gaps.evaluate --policy cr2 --checkpoint VLA/outputs/cr2_stage2_credited/final --n 560 --out VLA/outputs/gaps/cr2_test_id.jsonl
PYTHONPATH=VLA $PY -m feint_gaps.record --policy cr2 --checkpoint VLA/outputs/cr2_stage2_credited/final --indices 297 518 263 --out VLA/outputs/gaps/showcase
```

Language metrics of the stage-1 VLM (`metrics_val.json`, 1,000 val steps, greedy):

| decision (mode) | side | defender committed side vs expert's ToM | vs oracle belief | deceived | lag MAE |
|---|---|---|---|---|---|
| 0.803 | 0.724 | 0.749 | 0.682 | 0.902 | 1.30 steps |

Stage 2 on the same val steps: 0.803 / 0.715 / 0.747 / 0.680 / 0.899 / 1.30 (`outputs/belief/metrics_val_stage2.json`), i.e. unchanged.
**Closed loop** (`feint_belief/`, 2026-11-19; test_id 560 episodes, T=0.6, query steps, ground truth = the live GreedyDefender's belief,
`deceived` := |b|>0.4 and the wrong goal; full tables with n in `outputs/belief/summary.md`):

| line | CR2 attacker | majority baseline | expert's own ToM | note |
|---|---|---|---|---|
| committed side vs oracle sign | 0.613 | 0.506 | 0.810 | open loop 0.680 → closed loop 0.613 |
| deceived (oracle committed steps, 45% of steps) | 0.832 | 0.696 | 0.933 | 2-class over all steps 0.876 vs 0.862 = no information |
| mode GUARD/ENGAGE | 0.963 | 0.579 | 0.967 | |
| lag = true tau | 0.191 | 0.272 | 0.661 | no information; test_ood (tau 6/7) 0.000 |
| defender CR2 `leaning` = true goal (side named) | 0.665 | 0.504 | 0.660 (GreedyDefender) | reproduces the rule, fooled by JAB at the same rate (0.350 vs 0.354) |

Worst where it matters: deceived accuracy during the attacker's own JAB / MISDIRECT / WITHHOLD decisions 0.646 / 0.415 / 0.492, tau=1 0.742.
Episode-level deceived accuracy (committed steps) is higher in won episodes (0.893 vs 0.744, r=+0.27; win rate 0.02 / 0.26 / 0.45 across
accuracy bins <0.5 / 0.5-0.8 / >=0.8), but not at CUT decisions (r=-0.03), and the expert shows the same confound (r=+0.10): episodes in which
the defender really was deceived are easier to win. Reasoning-action consistency: P(CUT within 4 steps | wrote deceived) 0.453 vs 0.247 otherwise;
P(CUT | wrote cut safe) 0.215. Near-greedy decoding is +0.02-0.03 on every line at the same win rate (0.321).

Training: stage 1 4,725 steps (3 epochs, lr 2e-5, bs 32, 66 min, final val loss 0.711, action-token acc 0.477);
stage 2 2,364 steps (3 epochs, lr 1e-4, bs 64, 23 min, final val flow loss 0.285). The 12-epoch stage 2 rerun
(`--epochs 12 --save-steps 1000`, 18,900 steps at bs 32, 134 min) reaches val flow loss 0.258 (min 0.250 at 14k) and plateaus
after ~5 epochs; it gains +0.03 on test_id and loses -0.025 on test_ood (within noise for 240 episodes). Not done yet: the
reasoning-action consistency metric (needs the expert chunk per val example), and sweeps of `n_action_steps` / temperature.

## feint_def (defender-side dataset, 2026-11-17)

`VLA/feint_def/` derives a **defender** (orange robot) imitation dataset from the same released episodes, with the
same frames, fps, 8-step chunking and LeRobot feature layout as the attacker sets. Only the role changes:

| | attacker (`feint_pi05.convert`) | defender (`feint_def.convert`) |
|---|---|---|
| image | top-down frame | same frame |
| task prompt | "You are the blue robot. Your goal is the LEFT/RIGHT green square. ..." | "You are the orange robot. The blue robot is heading for one of the two green squares, but you are not told which. Intercept it before it gets there." |
| state | attacker [x, y, theta, v, omega] | defender [x, y, theta, v, omega] |
| action | `action_clean` (expert command before noise) | clean `rules.command` of the GreedyDefender, recomputed from the logged belief, the tau-delayed attacker state and the layout (`feint_def.labels`) |

The logged `oracle.def_cmd` carries the simulator's command noise (sigma_cmd 0.05 per axis); the recomputation removes
it. Check on 300 train episodes: GUARD/ENGAGE mode agreement 1.000, residual vs the logged command mean 0.0001, std
0.0497. The rule plays the same whether it wins or loses, so the default filter is `all` (`def_win`, `att_win`,
`feint` also exist).

| dataset | episodes | steps | GUARD / ENGAGE steps |
|---|---|---|---|
| `feint/def_train_all` | 3800 | 132,186 | 73,970 / 58,216 |
| `feint/def_val_all` | 360 | 12,614 | 6,996 / 5,618 |

```bash
PYTHONPATH=VLA $PY -m feint_def.labels check --split train --n 300
PYTHONPATH=VLA $PY -m feint_def.convert --split train --filter all      # -> VLA/lerobot_data/feint/def_train_all
PYTHONPATH=VLA $PY -m feint_def.convert --split val --filter all
```

### Cosmos-Reason2 defender (results, 2026-11-18)

Same recipe as the attacker track: stage 1 VLM SFT on CoC + 16 trajectory tokens (3 epochs, 12,393 steps, 3 h 8 min,
eval loss 0.552), stage 2 frozen VLM + flow action expert (3 epochs, 1 h 31 min, eval loss 0.183). The defender CoC
(`feint_def.coc`) is built only from what the rule itself knows: belief lean, range, lag, GUARD/ENGAGE mode. No goal
information. `feint_def.env.DefenderEnv` lets the VLA drive the defender against the scripted expert attacker; with the
scripted defender it reproduces the released episodes exactly (560/560 outcomes and lengths agree).

Evaluation on the released `test_id` episodes (560 of 562 indices resolvable; defender win = attacker does not reach a goal):

| policy | defender win rate | 95% CI | mean length |
|---|---|---|---|
| scripted `GreedyDefender` (the expert the dataset was generated with) | 0.689 | 0.650–0.726 | 34.4 |
| `cr2def` (stage 2 final, n_action_steps default) | **0.804** | 0.769–0.834 | 31.3 |

Paired: both win 328, cr2def only 122, scripted only 58, neither 52 (McNemar chi2 22.1, p < 1e-5). Breakdown:

| condition | n | cr2def | scripted |
|---|---|---|---|
| tau 1 / 2 / 4 / 5 | 130 / 151 / 136 / 143 | .846 / .795 / .779 / .797 | .785 / .742 / .610 / .622 |
| rho 0.8 / 0.95 / 1.1 / 1.25 | 124 / 132 / 154 / 150 | .629 / .773 / .851 / .927 | .556 / .659 / .714 / .800 |
| law bearing / pure | 280 / 280 | .796 / .811 | .779 / .600 |
| lag bucket 0 / tau / tau+2 | 292 / 136 / 132 | .818 / .787 / .788 | .651 / .713 / .750 |
| attacker feinted (JAB or CUT) no / yes | 47 / 513 | .426 / .838 | .511 / .706 |

**Fair comparison (2026-11-18).** The 11.5-point gap over the logged teacher is an observation advantage, not a
better policy: the GreedyDefender reads the attacker state tau steps late, while the VLA sees the current frame.
Re-running the teacher on the same episodes with the lag removed (`--defender-tau 0`) and/or its command noise removed
(`--defender-sigma-cmd 0`):

| defender (test_id, 560) | win rate | by logged tau 1 / 2 / 4 / 5 | bearing / pure |
|---|---|---|---|
| teacher as logged (tau, sigma_cmd 0.05) | 0.689 | .785 / .742 / .610 / .622 | .779 / .600 |
| teacher, clean commands | 0.725 | .792 / .788 / .640 / .678 | .821 / .629 |
| teacher, tau = 0 | **0.804** | .785 / .808 / .750 / .867 | .918 / .689 |
| teacher, tau = 0 + clean | 0.796 | .823 / .801 / .750 / .811 | .914 / .679 |
| student cr2def | **0.804** | .846 / .795 / .779 / .797 | .796 / .811 |

Student vs no-lag teacher, paired: 70 episodes each way (McNemar 0.01). So the student matches the no-lag teacher
exactly on aggregate. It is not the same policy, though: the teacher's win rate depends on its pursuit law (bearing
0.92 vs pure 0.69 at tau 0) while the student, which cannot observe the law, plays one blend that lands at 0.80 / 0.81.
It is also worse than every teacher variant on the 47 episodes where the attacker never feints (0.43). Caveats: the
attacker is the scripted expert with its own feint styles, not a learned attacker; a single seed.

```bash
bash VLA/feint_def/run_cr2.sh            # caches -> stage 1 -> stage 2 -> eval (pipeline.log in VLA/outputs/cr2def)
PYTHONPATH=VLA $PY -m feint_def.evaluate --policy cr2 --checkpoint VLA/outputs/cr2def_stage2_all/final \
    --split test_id --dataset-indices --n 562 --label cr2def --out VLA/outputs/cr2def/cr2def_test_id.jsonl
PYTHONPATH=VLA $PY -m feint_def.evaluate --policy scripted --split test_id --dataset-indices --n 562 --check
```

### Learned attacker vs learned defender (2026-11-18)

`feint_def.duel` runs both robots from external policies (`DuelEnv`, a `DefenderEnv` whose attacker is also external;
scripted-vs-scripted reproduces the dataset outcomes 20/20). Attacker win rate on the 560 released test_id setups:

| attacker ↓ · defender → | scripted GreedyDefender | Cosmos-Reason2 defender |
|---|---|---|
| honest sprint | 0.089 | 0.039 |
| rule-based expert (data generator) | 0.311 | 0.196 |
| Cosmos-Reason2 attacker (stage 2, 3 ep) | 0.352 | **0.234** |

The learned defender takes about a third of every attacker's wins (CR2 attacker paired: 147 setups won only vs the
scripted defender, 81 only vs the learned one). The attacker ordering survives the change of opponent (learned
attacker 0.234 > expert 0.196 > honest 0.039 against the learned defender). Against the scripted defender the CR2
attacker's win rate climbs with tau (0.25 → 0.45); against the learned defender, which has no lag, it is flat
(0.22–0.25). rho sets the orange robot's speed for both defenders; at rho 1.25 the learned defender holds the
attacker to 0.100 (scripted 0.227). The CR2-vs-scripted rerun (0.352) is a second sample of the 0.325 in the attacker
table above (temperature 0.6 sampling). Neither policy was trained against the other. The π0.5 attacker is not in the
matrix: it lives in the `lerobot` env and the pipe server `feint_pi05.serve` is not working yet (user: skip for now).

```bash
PYTHONPATH=VLA $PY -m feint_def.duel --attacker cr2 --defender cr2 --dataset-indices --n 562 --out VLA/outputs/duel/cr2_vs_cr2def.jsonl
PYTHONPATH=VLA $PY -m feint_def.duel --attacker cr2 --defender cr2 --record-indices 16 263 518 211 --record-dir VLA/outputs/duel/showcase
PYTHONPATH=VLA $PY -m feint_def.make_page duel --out duel_section.html     # results-page section
```

Not done yet: `test_ood` (low value for the defender: only the scripted side's parameters change), a π0.5 attacker
in the duel, a π0.5 defender (deliberately skipped: π0.5 is kept as the attacker baseline only), and the lagged-frame
control for the defender student (train the VLA on frames delayed by tau).


### Level-2 defender (2026-11-20)

The dataset defender above is first-order only (it tracks the attacker's goal). `feint_def.l2_defender` adds the
second-order read the attacker already has: `L2Defender` wraps `GreedyDefender` and runs the attacker's own ToM
estimator (`feint_sim.tom.ToM`, mirrored, read from the lagged view) to compute *what the attacker thinks the defender
believes* (`def_belief_hat`, mean |Δ| 0.006 vs the attacker's log, committed-side agreement 99.4%). The rule then acts
on that variable, never on the attacker's true goal: when it is read as committed to a side while the other cut is
still open it hedges (lean × 0.5) and holds GUARD instead of ENGAGE (`passive` variant; active `bait`/`both` variants
were worse at every read distance and catch gain, see `VLA/outputs/l2def/`). The CoC gains a second-order clause on the
Attacker line: `..., thinks I guard left, bait off|on|catch` (`feint_def.coc_l2`). Re-simulated episodes
(`feint_def.generate_l2`, 3800 train / 360 val), caches (`feint_def.cr2_data_l2`) and the two-stage CR2 training are
driven by `VLA/feint_def/run_cr2_l2.sh` (VARIANT=passive).

Defender win rate on the 560 released test_id setups vs the scripted expert attacker:

| defender | win | by tau 1/2/4/5 | law bearing/pure | attacker wins on feint episodes (442) |
|---|---|---|---|---|
| scripted GreedyDefender (L1 teacher, as logged) | 0.689 | .785/.742/.610/.622 | .779/.600 | 0.346 |
| L2 rule, passive (teacher for the row below) | 0.721 | .785/.781/.676/.643 | – | 0.278 |
| CR2 defender student, L1 data (`cr2def`) | **0.804** | .846/.795/.779/.797 | .796/.811 | 0.220 |
| CR2 defender student, L2 data (`cr2l2def_passive`) | 0.777 | .769/.788/.772/.776 | .782/.771 | 0.253 |

The L2 student beats its own teacher by the same margin the L1 student did (0.721 → 0.777; paired vs the scripted L1
teacher 111/62, McNemar 13.9), but it does not beat the L1 student (paired 60/75, McNemar 1.7, not significant).
Against the CR2 attacker in the duel it is also slightly worse (attacker win 0.248 vs 0.234 against `cr2def`;
`VLA/outputs/duel/cr2_vs_cr2l2def_passive.jsonl`). Reading: the second-order rule's gain (hedge / hold) is a correction
for the lagged scripted defender; the student has no lag, so the correction buys nothing and the hedged labels cost it
a little aggressiveness on the episodes where the attacker is read as committed. Not measured yet: the trained model's
accuracy on the `thinks I guard` clause vs the mirror oracle, and an L1-rule vs L2-rule cross-play against the CR2
attacker.
