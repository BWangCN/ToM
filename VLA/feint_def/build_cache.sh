#!/usr/bin/env bash
# Defender CR2 token caches: train in N parts + val, with capped CPU threads (torch intra-op threads thrash otherwise).
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/cosmos/bin/python}
N=${N:-6}
export PYTHONPATH=VLA OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p VLA/outputs/cr2def
for k in $(seq 0 $((N-1))); do
  nohup $PY -m feint_def.cr2_data build-cache --split train --filter all --part $k --nparts $N > VLA/outputs/cr2def/cache_train_p$k.log 2>&1 &
done
nohup $PY -m feint_def.cr2_data build-cache --split val --filter all > VLA/outputs/cr2def/cache_val.log 2>&1 &
wait
echo "cache build done: $(date)"
