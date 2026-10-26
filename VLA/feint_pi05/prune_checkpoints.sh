#!/usr/bin/env bash
# bash VLA/feint_pi05/prune_checkpoints.sh [loop]
# Disk hygiene for VLA/outputs/*/checkpoints: optimizer state (training_state, ~13 GB) is kept only for the
# latest checkpoint; model weights (pretrained_model, ~7 GB) are kept for the latest checkpoint, the best
# evaluated one (test_id win rate) and any checkpoint not evaluated yet. With "loop", repeats every 5 minutes.
set -uo pipefail
cd "$(dirname "$0")/../.."
prune() {
  for job in VLA/outputs/pi05_*; do
    [ -d $job/checkpoints ] || continue
    last=$(readlink $job/checkpoints/last 2>/dev/null || true)
    best=$(for f in $job/eval_test_id_*.jsonl; do [ -f "$f" ] || continue
             step=${f##*eval_test_id_}; step=${step%.jsonl}
             echo "$(grep -c '"outcome": "win"' $f) $step"; done | sort -n | tail -1 | cut -d' ' -f2)
    for ck in $job/checkpoints/[0-9]*; do
      step=$(basename $ck)
      [ "$step" = "$last" ] && continue
      [ -d $ck/training_state ] && { rm -rf $ck/training_state; echo "pruned $ck/training_state"; }
      [ "$step" = "$best" ] && continue
      [ -f $job/eval_test_id_$step.jsonl ] || continue
      [ -d $ck/pretrained_model ] && { rm -rf $ck; echo "removed $ck (evaluated, not best)"; }
    done
  done
  df -h /home | tail -1
}
if [ "${1:-}" = loop ]; then while true; do prune; sleep 300; done; else prune; fi
