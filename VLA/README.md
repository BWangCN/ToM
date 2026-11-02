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
