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

Not done yet: training a defender policy on it, a `FeintEnv` subclass that lets a VLA drive the defender, and the
Cosmos-Reason2 branch (defender CoC from `def_belief`/`def_mode` and the attacker's logged intent).
