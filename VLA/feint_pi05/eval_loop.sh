#!/usr/bin/env bash
# bash VLA/feint_pi05/eval_loop.sh <job> <gpu> [split] [n]
# Evaluates every checkpoint of VLA/outputs/<job> that has no eval file yet; exits when training is over
# (no lerobot-train process for the job) and every checkpoint is evaluated.
set -uo pipefail
cd "$(dirname "$0")/../.."
JOB=$1; GPU=$2; SPLIT=${3:-test_id}; N=${4:-560}
PY=~/miniconda3/envs/lerobot/bin/python
while true; do
  did=0
  for ck in $(ls -d VLA/outputs/$JOB/checkpoints/[0-9]* 2>/dev/null | sort); do
    step=$(basename $ck); out=VLA/outputs/$JOB/eval_${SPLIT}_${step}.jsonl
    [ -f "$out" ] && continue
    [ -f "$ck/pretrained_model/model.safetensors" ] || continue
    sleep 30   # let the checkpoint finish writing
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=VLA $PY -m feint_pi05.evaluate --checkpoint $ck/pretrained_model \
      --label "${JOB#pi05_}@${step#00}:k2" --split $SPLIT --n $N --out $out > VLA/outputs/$JOB/eval_${SPLIT}_${step}.log 2>&1
    tail -1 VLA/outputs/$JOB/eval_${SPLIT}_${step}.log; did=1
  done
  if [ $did = 0 ]; then
    pgrep -f "job_name=$JOB( |$)" >/dev/null || { echo "$JOB: training finished, all checkpoints evaluated"; break; }
    sleep 120
  fi
done
