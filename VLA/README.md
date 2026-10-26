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
