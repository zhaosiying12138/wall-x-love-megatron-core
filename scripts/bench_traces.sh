#!/bin/bash
# Profiler traces (4 steps) for the GPU-busy / gap analysis of S1: results/traces/<tag>.json, read by
# analysis/trace_busy.py -> results/e1_busy.json.  Timing numbers of these runs are not used (profiler
# overhead); the corresponding timing runs come from scripts/bench_matrix.sh E1.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$WXLM_ROOT"
mkdir -p results/traces
T="--warmup 6 --steps 10 --prof-steps 4 --no-metrics"
run() {   # run TAG [flags...]
  local tag=$1; shift
  if [ -f "results/traces/$tag.json" ]; then echo "skip $tag"; return; fi
  timeout 1200 bash scripts/bench.sh "trace_$tag" "$@" $T --trace "results/traces/$tag.json" > "logs/trace_$tag.out" 2>&1
  echo "    exit=$? $tag $(ls -la "results/traces/$tag.json" 2>/dev/null | awk '{print $5}') bytes"
  sleep 10
}
run mce_B4 --micro-batch-size 4 --global-batch-size 4
run mcg_B4 --micro-batch-size 4 --global-batch-size 4 --cuda-graph manual
run mce_B1 --micro-batch-size 1 --global-batch-size 1
run mcg_B1 --micro-batch-size 1 --global-batch-size 1 --cuda-graph manual
echo "=== traces done $(date +%H:%M:%S)"
