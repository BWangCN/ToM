#!/usr/bin/env bash
# Defender Cosmos-Reason2 pipeline, same recipe as the attacker (feint_cr2): stage 1 (VLM SFT, 3 epochs, lr 2e-5,
# bs 8 x accum 4) -> stage 2 (frozen VLM + flow expert, 3 epochs, lr 1e-4) -> closed-loop eval on the released test_id
# episodes against the scripted expert attacker. Waits for a GPU with >= MIN_FREE_MB free before each stage.
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/cosmos/bin/python}
export PYTHONPATH=VLA
DATA=${DATA:-VLA/cr2_data/def_train_all}
VAL=${VAL:-VLA/cr2_data/def_val_all}
S1=${S1:-VLA/outputs/cr2def_stage1_all}
S2=${S2:-VLA/outputs/cr2def_stage2_all}
EPOCHS=${EPOCHS:-3}
MIN_FREE_MB=${MIN_FREE_MB:-60000}

pick_gpu() {   # prints the index of the GPU with the most free memory if it has >= MIN_FREE_MB, else nothing
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 |
    awk -F', *' -v m="$MIN_FREE_MB" '$2 >= m {print $1}'
}
wait_gpu() {
  local g
  while true; do g=$(pick_gpu); [ -n "$g" ] && { echo "$g"; return; }; sleep 60; done
}
wait_cache() {   # all cache parts finished (index_p*.json present for every running part) and the builders exited
  until [ -f VLA/outputs/cr2def/cache_all.log ] && grep -q "cache build done" VLA/outputs/cr2def/cache_all.log; do sleep 60; done
}

echo "[$(date)] waiting for caches"; wait_cache
echo "[$(date)] caches: $(ls $DATA/shard_*.pt | wc -l) train shards, $(ls $VAL/shard_*.pt | wc -l) val shards"

if [ ! -f $S1/final/config.json ]; then
  G=$(wait_gpu); echo "[$(date)] stage 1 on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY -m feint_cr2.train --stage 1 --data $DATA --val $VAL --out $S1 --epochs $EPOCHS --save-only-model --save-steps 1000 \
    > VLA/outputs/cr2def_stage1_all.log 2>&1
fi
if [ ! -f $S2/final/config.json ]; then
  G=$(wait_gpu); echo "[$(date)] stage 2 on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY -m feint_cr2.train --stage 2 --init $S1/final --data $DATA --val $VAL --out $S2 --epochs $EPOCHS --save-only-model --save-steps 1000 \
    > VLA/outputs/cr2def_stage2_all.log 2>&1
fi
G=$(wait_gpu); echo "[$(date)] eval on GPU $G"
CUDA_VISIBLE_DEVICES=$G $PY -m feint_def.evaluate --policy cr2 --checkpoint $S2/final --split test_id --dataset-indices \
  --n 562 --label cr2def --out VLA/outputs/cr2def/cr2def_test_id.jsonl > VLA/outputs/cr2def/eval_cr2def_test_id.log 2>&1
$PY -m feint_def.evaluate --policy scripted --split test_id --dataset-indices --n 562 --check \
  --out VLA/outputs/cr2def/scripted_test_id.jsonl > VLA/outputs/cr2def/eval_scripted_test_id.log 2>&1
echo "[$(date)] done"; tail -2 VLA/outputs/cr2def/eval_cr2def_test_id.log VLA/outputs/cr2def/eval_scripted_test_id.log
