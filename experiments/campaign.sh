#!/bin/bash
# Full computational campaign of the article (CPLEX, 300 s per method and instance, one thread per job).
# Usage:   bash experiments/campaign.sh [number_of_parallel_jobs]      (default 6)
# Every job writes its own results/<experiment>_<job>.jsonl and skips finished keys, so the script can be
# stopped and restarted at any time.  Logs go to results/logs/.  The Mac is kept awake with caffeinate.
set -u
cd "$(dirname "$0")/.."
JOBS=${1:-6}
PY=${PYTHON:-python}
SOLVER=${SOLVER:-cplex}
BUDGET=${BUDGET:-300}
mkdir -p results/logs
if [ "$SOLVER" = cplex ]; then $PY experiments/check_cplex.py || exit 1; fi

run() {                      # run <tag> <args...>
  local tag=$1; shift
  echo "$(date '+%F %T')  start $tag"
  caffeinate -i $PY experiments/run.py "$@" --solver "$SOLVER" --budget "$BUDGET" --threads 1 \
      > "results/logs/$tag.log" 2>&1
  echo "$(date '+%F %T')  done  $tag (exit $?)"
}
export -f run
export PY SOLVER BUDGET

cat > results/logs/jobs.txt <<JOBS
compare_S   compare  --sizes S40 S60 S80 --seeds 0-9 --out compare_S.jsonl
compare_M1  compare  --sizes M100        --seeds 0-9 --out compare_M1.jsonl
compare_M2  compare  --sizes M150        --seeds 0-9 --out compare_M2.jsonl
compare_M3  compare  --sizes M200        --seeds 0-9 --out compare_M3.jsonl
compare_L1  compare  --sizes L200        --seeds 0-9 --out compare_L1.jsonl
compare_L2  compare  --sizes L250        --seeds 0-9 --out compare_L2.jsonl
compare_L3  compare  --sizes L300        --seeds 0-9 --out compare_L3.jsonl
demo        demo
tradeoff    tradeoff --instance M150 --seeds 0-4 --methods DeNAD Greedy
failures    failures --instance M150 --seeds 0-4 --methods DeNAD Greedy --trials 100
highrate    highrate --instance S60  --seeds 0-4 --methods DeNAD Greedy
JOBS

# longest jobs first; xargs keeps JOBS of them running at a time
awk '{tag=$1; $1=""; print tag $0}' results/logs/jobs.txt | \
  xargs -P "$JOBS" -L 1 bash -c 'run "$@"' _

$PY experiments/report.py --res results --out report
$PY experiments/plot_designs.py --res results/demo.jsonl --out report/fig_demo.pdf
echo "All done. Tables and figures are in report/, the numbers quoted in the text in report/summary.txt"
