#!/bin/bash
# Runs the whole rank-1 reproduction once its inputs exist. Waits on the
# background jobs by pid so nothing shares the GPU with the eval detection.
#   $1 = pid of the interference download, $2 = pid of the last GPU user to wait for
set -e
PY=/home/johannes/projects/birds_counting/.venv/bin/python
cd "$(dirname "$0")"
wait_pid() { while kill -0 "$1" 2>/dev/null; do sleep 30; done; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "waiting for downloads (pid $1)"; wait_pid "$1"
log "convert"; $PY scripts/prepare_sources.py convert
log "waiting for GPU (pid $2)"; wait_pid "$2"
log "filter (ARIA on Xeno-Canto)"; $PY scripts/prepare_sources.py filter
log "snippets"; $PY scripts/prepare_sources.py snippets
log "build synthetic set"; $PY scripts/build_synthetic.py
for s in 0 1 2; do
  log "train seed $s"; $PY crnn.py train --seed $s > results/train_seed$s.log 2>&1 &
done
wait
for s in 0 1 2; do
  log "infer seed $s"; $PY infer_aggregate.py --checkpoint results/crnn_seed$s/best.pt > results/infer_seed$s.log 2>&1
done
log "done"
