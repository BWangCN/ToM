#!/usr/bin/env bash
# Phase 1 baseline runs, one lane of jobs after another (start the lanes in tmux; logs under OUTPUT_ROOT/logs).
#   selfplay/phase1.sh <lane name> <job> [<job> ...]      job = "<run name>|<selfplay.baseline arguments>"
# Each job writes to OUTPUT_ROOT/runs/<run name> and is restarted with --resume (finished matchups are kept) when it
# dies, for example when a neighbour's job takes the shared GPU's memory; it waits when no GPU has the memory.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/cosmos/bin/python}
ROOT=${OUTPUT_ROOT:-/srv/shared/mkim229/ToM/selfplay}
lane=$1; shift
mkdir -p "$ROOT/logs"
for job in "$@"; do
  name=${job%%|*}; args=${job#*|}
  for try in $(seq 1 40); do
    echo "$(date '+%F %T') [$lane] start $name (try $try)" | tee -a "$ROOT/logs/phase1-$lane.log"
    # shellcheck disable=SC2086
    $PY -m selfplay.baseline $args --resume "$ROOT/runs/$name" >> "$ROOT/logs/phase1-$lane.log" 2>&1 && break
    echo "$(date '+%F %T') [$lane] $name stopped; retry in 120 s" | tee -a "$ROOT/logs/phase1-$lane.log"
    sleep 120
  done
done
echo "$(date '+%F %T') [$lane] lane finished" | tee -a "$ROOT/logs/phase1-$lane.log"
