#!/usr/bin/env bash
# One-time setup for VLA/feint_cr2: conda env `cosmos`, pinned deps, alpamayo1_5, backbone download. Re-runnable.
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV=~/miniconda3/envs/cosmos
[ -x "$ENV/bin/python" ] || conda create -y -q -n cosmos python=3.12
$ENV/bin/pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
$ENV/bin/pip install -q transformers==4.57.1 accelerate einops hydra-core pillow pytest huggingface_hub qwen-vl-utils
# alpamayo1_5 declares flash-attn and physical-ai-av as deps; install without deps and add what it imports
$ENV/bin/pip install -q --no-deps "git+https://github.com/NVlabs/alpamayo1.5@36aeb4c5938cbc2eb2aed33b22434773da4ab639"
$ENV/bin/pip install -q "av>=16.0.1" "pandas>=2.3.3" "matplotlib>=3.10.7" "seaborn>=0.13.2" "hydra-colorlog>=1.2.0" scipy
# prebuilt flash-attn wheel for torch 2.8 / cu12 / py3.12 (source build fails under pip's isolated build env)
$ENV/bin/pip install -q "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" \
  || echo "flash-attn unavailable: run with --attn sdpa"
$ENV/bin/pip install -q -e VLA/sim_code/feint-sim-1.6.0
# backbone (gated: accept https://huggingface.co/nvidia/Cosmos-Reason2-2B first)
if $ENV/bin/python -c "from huggingface_hub import hf_hub_download as d; d('nvidia/Cosmos-Reason2-2B','config.json')" 2>/dev/null; then
  [ -f VLA/checkpoints/Cosmos-Reason2-2B/config.json ] || $ENV/bin/hf download nvidia/Cosmos-Reason2-2B --local-dir VLA/checkpoints/Cosmos-Reason2-2B
else
  echo "No access to nvidia/Cosmos-Reason2-2B yet. Accept the gate at https://huggingface.co/nvidia/Cosmos-Reason2-2B and re-run."
fi
$ENV/bin/python -c "import torch, transformers, alpamayo1_5; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
