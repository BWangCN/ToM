#!/usr/bin/env bash
# After the output-order rerun: the phase-0 format checks, the phase-1 matrix with the settings of section 15
# (temperature 0.7 with the action-block mask, evaluation sets balanced over rho), the diversity test and the
# phase-2 measurements that need no decision. Waits for the four checkpoints, then runs everything in lanes.
#   selfplay/rerun_pipeline.sh
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/cosmos/bin/python}
ROOT=${OUTPUT_ROOT:-/srv/shared/mkim229/ToM/selfplay}
CFG="--config configs/selfplay/rerun.yaml"
LOG=$ROOT/logs/rerun-pipeline.log
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
until [ -f $ROOT/ckpt/cr2bf_att_stage2/final/config.json ] && [ -f $ROOT/ckpt/cr2bf_l2def_stage2/final/config.json ]; do sleep 60; done
log "checkpoints ready"
run() {  # retry while no GPU has the memory
  for try in $(seq 1 60); do "$@" >> $LOG 2>&1 && return 0; log "retry: $*"; sleep 120; done; return 1
}
run $PY -m selfplay.audit.format_rerun $CFG && log "format checks done"
T="--set eval_test_v2 --batch-size 128 --need-mib 13000"
M3="--matchups sft_att__sft_def sft_att__l1 default__sft_def"
$PY -m selfplay.baseline $CFG --path scripted --set eval_test_v2 --resume $ROOT/runs/r1-scripted-eval_test_v2 >> $LOG 2>&1
( selfplay/phase1.sh RA "r1-token-T0.7-mask-eval_test_v2|$CFG --path token $T" \
    "r1-token-T0-eval_dev_v2-rep1|$CFG --path token --temperature 0 --no-mask --set eval_dev_v2 --batch-size 128 --need-mib 13000 $M3" \
    "r1-token-T0-eval_dev_v2-rep2|$CFG --path token --temperature 0 --no-mask --set eval_dev_v2 --batch-size 128 --need-mib 13000 $M3" ) &
sleep 150
( selfplay/phase1.sh RB "r1-expert-eval_test_v2|$CFG --path expert --set eval_test_v2 --batch-size 64 --need-mib 14000" \
    "r1-token-T0-eval_test_v2|$CFG --path token --temperature 0 --no-mask $T" ) &
sleep 150
( run $PY -m selfplay.diversity $CFG --temperature 0.5; run $PY -m selfplay.diversity $CFG --temperature 0.7 --mask; \
  run $PY -m selfplay.audit.reproduction $CFG; PYTHONPATH=VLA $PY -m selfplay.audit.label_validation $CFG >> $LOG 2>&1; log "lane RC finished" ) &
wait
log "pipeline finished"
