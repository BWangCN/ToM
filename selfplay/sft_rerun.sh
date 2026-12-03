#!/usr/bin/env bash
# Output-order rerun (brief section 15, 2026-12-03): stage 1 and stage 2 of one role on the reordered SFT targets
# (selfplay.sft_order), with the existing trainer feint_cr2.train and the settings of the original runs.
#   selfplay/sft_rerun.sh attacker | defender
# Checkpoints go to OUTPUT_ROOT/ckpt/cr2bf_{att,l2def}_stage{1,2}; the existing checkpoints are not touched.
# A stage starts only when a GPU has its measured peak plus 20 % free (stage 1: 24.5 GiB reserved at batch 8;
# stage 2: 9.6 GiB at batch 8, 15.5 GiB at batch 16), and is skipped if its final checkpoint exists.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/cosmos/bin/python}
ROOT=${OUTPUT_ROOT:-/srv/shared/mkim229/ToM/selfplay}
export PYTHONPATH=VLA TOKENIZERS_PARALLELISM=false
role=$1
case $role in
  attacker) name=cr2bf_att;   s2bs=16 ;;   # the original attacker stage 2 ran 2,364 steps = an effective batch of 64
  defender) name=cr2bf_l2def; s2bs=8 ;;
  *) echo "role?"; exit 1 ;;
esac
DATA=$ROOT/sft_bf/${role}_train; VAL=$ROOT/sft_bf/${role}_val
S1=$ROOT/ckpt/${name}_stage1; S2=$ROOT/ckpt/${name}_stage2
LOG=$ROOT/logs/sft-rerun-$role.log
mkdir -p $ROOT/ckpt $ROOT/logs
log() { echo "$(date '+%F %T') [$role] $*" | tee -a $LOG; }
wait_gpu() {   # $1 = MiB needed, margin included
  while true; do
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | awk -F', *' -v m="$1" '$2 >= m {print $1}')
    [ -n "$g" ] && { echo "$g"; return; }
    sleep 60
  done
}
if [ ! -f $S1/final/config.json ]; then
  G=$(wait_gpu 30100); log "stage 1 on GPU $G: $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | tr '\n' ';')"
  CUDA_VISIBLE_DEVICES=$G $PY -m feint_cr2.train --stage 1 --data $DATA --val $VAL --out $S1 --epochs 3 --save-only-model --save-steps 1000 > $ROOT/logs/sft-rerun-$role-stage1.log 2>&1 || { log "stage 1 FAILED"; exit 1; }
  log "stage 1 done"
fi
if [ ! -f $S2/final/config.json ]; then
  G=$(wait_gpu 19100); log "stage 2 on GPU $G: $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | tr '\n' ';')"
  CUDA_VISIBLE_DEVICES=$G $PY -m feint_cr2.train --stage 2 --init $S1/final --data $DATA --val $VAL --out $S2 --epochs 3 --bs $s2bs --save-only-model --save-steps 1000 > $ROOT/logs/sft-rerun-$role-stage2.log 2>&1 || { log "stage 2 FAILED"; exit 1; }
  log "stage 2 done"
fi
log "rerun finished"
