#!/bin/bash
# Full run of WP-G-10, each step resumable (finished pools, clip sets, checkpoints, clip counts are skipped).
#   ./run_all.sh [prereg|pools|build|train|infer|dev|eval]...     no argument = all steps in order
# Training: at most 3 GPU jobs at once (workpackages/README.md).
set -e
cd "$(dirname "$0")"
PY=/home/johannes/projects/birds_counting/.venv/bin/python
LOG=/home/johannes/projects/bird_population/data/mix/synthaug/logs
mkdir -p "$LOG"
export PY LOG
log() { echo "[$(date +%H:%M:%S)] $*"; }
jobs_list() { $PY -c "import arms as A; [print(sp, arm, s) for sp in A.SPECIES for arm in A.ARMS for s in A.SEEDS[sp][arm]]"; }

for step in ${@:-prereg pools build train infer dev eval}; do
  log "$step"
  case $step in
    prereg) [ -f prereg.json ] && $PY prereg.py --check || $PY prereg.py ;;
    pools)  CUDA_VISIBLE_DEVICES=0 $PY pools.py > "$LOG/pools.log" 2>&1 ;;
    build)  for sp in flamingo quelea ibis; do for arm in A B C; do $PY build.py $sp $arm >> "$LOG/build.log" 2>&1; done; done ;;
    train)  jobs_list | CUDA_VISIBLE_DEVICES=0 xargs -P ${TRAIN_JOBS:-3} -L 1 sh -c \
              '$PY train.py $0 $1 --seed $2 > "$LOG/train_$0_$1_seed$2.log" 2>&1 || echo "FAILED $0 $1 $2"' ;;
    infer)  for sp in flamingo quelea ibis; do for arm in A B C; do
              CUDA_VISIBLE_DEVICES=0 $PY infer.py $sp $arm >> "$LOG/infer.log" 2>&1; done; done ;;
    dev)    $PY evaluate.py dev ;;
    eval)   $PY evaluate.py eval --factorial ;;
    *)      echo "unknown step $step"; exit 2 ;;
  esac
done
log "done"
