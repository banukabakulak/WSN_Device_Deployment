#!/bin/bash
# Second pass after two fixes found in the first campaign:
#  (1) CNAD: frame count F_j = ceil(h_j/P_pay) (upper part of S28)  -> recompute CNAD and CNAD-WS everywhere;
#  (2) DeNAD/NTD: degree requirement over the radios still allowed  -> repeat DeNAD runs that gave no design.
# Greedy results and successful DeNAD results are kept; CNAD-WS is warm-started from the DeNAD design.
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
  caffeinate -i $PY experiments/run.py "$@" --solver "$SOLVER" --budget "$BUDGET" --threads 1 \
      > "results/logs/redo_$tag.log" 2>&1
  echo "$(date '+%F %T')  done  $tag (exit $?)"
}
export -f run
export PY SOLVER BUDGET
R="--redo CNAD CNAD-WS --redo-failed DeNAD"
printf "%s\n" \
  "L3 compare --sizes L300 --seeds 0-9 --out compare_L3.jsonl $R" \
  "L2 compare --sizes L250 --seeds 0-9 --out compare_L2.jsonl $R" \
  "L1 compare --sizes L200 --seeds 0-9 --out compare_L1.jsonl $R" \
  "M3 compare --sizes M200 --seeds 0-9 --out compare_M3.jsonl $R" \
  "M2 compare --sizes M150 --seeds 0-9 --out compare_M2.jsonl $R" \
  "M1 compare --sizes M100 --seeds 0-9 --out compare_M1.jsonl $R" \
  "S  compare --sizes S40 S60 S80 --seeds 0-9 --out compare_S.jsonl $R" \
  "tradeoff tradeoff --instance M150 --seeds 0-4 --methods DeNAD Greedy --redo-failed DeNAD" \
  "failures failures --instance M150 --seeds 0-4 --methods DeNAD Greedy --trials 100 --redo-failed DeNAD" \
  "highrate highrate --instance S60 --seeds 0-4 --methods DeNAD Greedy --redo-failed DeNAD" | \
  xargs -P "$JOBS" -L 1 bash -c 'run "$@"' _
$PY experiments/report.py --res results --out report
$PY experiments/plot_designs.py --res results/demo.jsonl --out report/fig_demo.pdf
echo "All done."
