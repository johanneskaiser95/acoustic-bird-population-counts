#!/bin/bash
# Full pipeline for one species: sources -> synthetic set -> 3 seeds -> dev evaluation.
#   ./run_all.sh quelea
# Assumes the Xeno-Canto download and conversion already ran (prepare.py <sp> download convert).
set -e
PY=/home/johannes/projects/birds_counting/.venv/bin/python
SP=$1
cd "$(dirname "$0")"
mkdir -p results
log() { echo "[$(date +%H:%M:%S)] $SP · $*"; }

log "filter + snippets + background"
$PY prepare.py "$SP" filter snippets background
log "synthetischer Datensatz"
$PY build_synthetic.py "$SP"
for s in 0 1 2; do
  log "train seed $s"
  $PY train.py "$SP" --seed $s > "results/train_${SP}_seed${s}.log" 2>&1 &
done
wait
for s in 0 1 2; do
  log "dev-Auswertung seed $s"
  $PY evaluate_dev.py "$SP" --checkpoint "results/${SP}_seed${s}/best.pt" > "results/dev_${SP}_seed${s}.log" 2>&1
done
log "fertig"
