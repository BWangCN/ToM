#!/usr/bin/env bash
# One-time environment setup for VLA/feint_pi05. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV=~/miniconda3/envs/lerobot
[ -x "$ENV/bin/python" ] || conda create -y -n lerobot python=3.10
$ENV/bin/pip install -q 'lerobot==0.4.4' accelerate safetensors num2words peft pytest
# pi0/pi0.5 need lerobot's patched transformers fork (the PyPI wheel cannot declare this git dependency)
$ENV/bin/pip install -q 'transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi' 'scipy>=1.10.1,<1.15'
# simulator from the dataset release
ZIP=data/feint-sim-vla-extract/feint-sim-vla-v1.6.0-2026-10-24/code/feint-sim-1.6.0-ea7ee99.zip
mkdir -p VLA/sim_code && unzip -oq "$ZIP" -d VLA/sim_code
$ENV/bin/pip install -q -e VLA/sim_code/feint-sim-1.6.0
# pi0.5 weights at a revision lerobot 0.4.4 can load
[ -f VLA/checkpoints/pi05_base_a538eb27/model.safetensors ] || \
  $ENV/bin/hf download lerobot/pi05_base --revision a538eb27 --local-dir VLA/checkpoints/pi05_base_a538eb27
echo "done. Accept https://huggingface.co/google/paligemma-3b-pt-224 on the Hub before training."
