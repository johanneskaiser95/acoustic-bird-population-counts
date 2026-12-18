#!/bin/bash
# Variant v2 (isolated-call snippets): train 3 seeds + infer, after the v1 chain ($1) frees the GPU.
set -e
PY=/home/johannes/projects/birds_counting/.venv/bin/python
cd "$(dirname "$0")"
export SYN_VARIANT=v2
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "waiting for v1 chain (pid $1)"; while kill -0 "$1" 2>/dev/null; do sleep 30; done
for s in 0 1 2; do log "train seed $s v2"; $PY crnn.py train --seed $s > results/train_seed${s}_v2.log 2>&1 & done
wait
for s in 0 1 2; do log "infer seed $s v2"; $PY infer_aggregate.py --checkpoint results/crnn_seed${s}_v2/best.pt > results/infer_seed${s}_v2.log 2>&1; done
log "done"
