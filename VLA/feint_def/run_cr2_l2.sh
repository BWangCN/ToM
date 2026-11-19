#!/usr/bin/env bash
# Level-2 defender Cosmos-Reason2 pipeline (VARIANT=passive|bait|both, default passive): wait for feint_def.generate_l2 episodes -> token caches (6 train parts + val)
# -> stage 1 -> stage 2 -> closed-loop eval vs the scripted expert attacker (test_id) -> duel vs the CR2 attacker.
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/cosmos/bin/python}
export PYTHONPATH=VLA TOKENIZERS_PARALLELISM=false
V=${VARIANT:-passive}           # feint_def.l2_defender.VARIANTS key
L=VLA/outputs/l2def/$V
EPIS=VLA/l2_data/$V/episodes
DATA=VLA/cr2_data/l2def_${V}_train
VAL=VLA/cr2_data/l2def_${V}_val
S1=VLA/outputs/cr2l2def_${V}_stage1
S2=VLA/outputs/cr2l2def_${V}_stage2
mkdir -p $L
EPOCHS=${EPOCHS:-3}
MIN_FREE_MB=${MIN_FREE_MB:-60000}
NPARTS=6
log() { echo "[$(date)] $*" | tee -a $L/pipeline.log; }

pick_gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | awk -F', *' -v m="$MIN_FREE_MB" '$2 >= m {print $1}'; }
wait_gpu() { local g; while true; do g=$(pick_gpu); [ -n "$g" ] && { echo "$g"; return; }; sleep 60; done; }

log "waiting for episode generation"
until [ "$(grep -l '"defender_win_rate"' $L/gen_train_p*.log $L/gen_val_p*.log 2>/dev/null | wc -l)" -ge 14 ]; do sleep 30; done
log "episodes: train $(ls $EPIS/train | wc -l), val $(ls $EPIS/val | wc -l)"

if [ ! -f $VAL/index_p0.json ]; then
  log "building caches"
  for p in $(seq 0 $((NPARTS-1))); do
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" $PY -m feint_def.cr2_data_l2 --split train --part $p --nparts $NPARTS --episodes $EPIS --out $DATA > $L/cache_train_p$p.log 2>&1 &
  done
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" $PY -m feint_def.cr2_data_l2 --split val --episodes $EPIS --out $VAL > $L/cache_val.log 2>&1 &
  wait
fi
log "caches: $(ls $DATA/shard_*.pt | wc -l) train shards, $(ls $VAL/shard_*.pt | wc -l) val shards"

if [ ! -f $S1/final/config.json ]; then
  G=$(wait_gpu); log "stage 1 on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY -m feint_cr2.train --stage 1 --data $DATA --val $VAL --out $S1 --epochs $EPOCHS --save-only-model --save-steps 1000 > $L/stage1.log 2>&1
fi
if [ ! -f $S2/final/config.json ]; then
  G=$(wait_gpu); log "stage 2 on GPU $G"
  CUDA_VISIBLE_DEVICES=$G $PY -m feint_cr2.train --stage 2 --init $S1/final --data $DATA --val $VAL --out $S2 --epochs $EPOCHS --save-only-model --save-steps 1000 > $L/stage2.log 2>&1
fi
G=$(wait_gpu); log "eval cr2l2def vs scripted attacker on GPU $G"
CUDA_VISIBLE_DEVICES=$G $PY -m feint_def.evaluate --policy cr2 --checkpoint $S2/final --split test_id --dataset-indices --n 562 --label cr2l2def_$V \
  --out $L/cr2l2def_test_id.jsonl > $L/eval_cr2l2def_test_id.log 2>&1
G=$(wait_gpu); log "duel cr2 attacker vs cr2l2def on GPU $G"
CUDA_VISIBLE_DEVICES=$G $PY -m feint_def.duel --attacker cr2 --defender cr2 --def-checkpoint $S2/final --dataset-indices --n 562 \
  --out VLA/outputs/duel/cr2_vs_cr2l2def_$V.jsonl > VLA/outputs/duel/cr2_vs_cr2l2def_$V.log 2>&1
log "done"
