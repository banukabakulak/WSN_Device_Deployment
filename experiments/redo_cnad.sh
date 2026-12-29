#!/bin/bash
# Recompute only CNAD and CNAD-WS for all comparison instances (after the frame-count fix, S28).
# Greedy and DeNAD results are kept; CNAD-WS is warm-started from the stored DeNAD design.
# Usage:  bash experiments/redo_cnad.sh [number_of_parallel_jobs]      (default 4)
set -u
cd "$(dirname "$0")/.."
JOBS=${1:-4}
PY=${PYTHON:-python}
SOLVER=${SOLVER:-cplex}
BUDGET=${BUDGET:-300}
mkdir -p results/logs
if [ "$SOLVER" = cplex ]; then $PY experiments/check_cplex.py || exit 1; fi
run() {
  local tag=$1; shift
  echo "$(date '+%F %T')  start $tag"
  caffeinate -i $PY experiments/run.py compare "$@" --redo CNAD CNAD-WS --solver "$SOLVER" \
      --budget "$BUDGET" --threads 1 > "results/logs/redo_$tag.log" 2>&1
  echo "$(date '+%F %T')  done  $tag (exit $?)"
}
export -f run
export PY SOLVER BUDGET
printf "%s\n" \
  "L3 --sizes L300 --seeds 0-9 --out compare_L3.jsonl" \
  "L2 --sizes L250 --seeds 0-9 --out compare_L2.jsonl" \
  "L1 --sizes L200 --seeds 0-9 --out compare_L1.jsonl" \
  "M3 --sizes M200 --seeds 0-9 --out compare_M3.jsonl" \
  "M2 --sizes M150 --seeds 0-9 --out compare_M2.jsonl" \
  "M1 --sizes M100 --seeds 0-9 --out compare_M1.jsonl" \
  "S  --sizes S40 S60 S80 --seeds 0-9 --out compare_S.jsonl" | \
  xargs -P "$JOBS" -L 1 bash -c 'run "$@"' _
$PY experiments/report.py --res results --out report
echo "All done."
