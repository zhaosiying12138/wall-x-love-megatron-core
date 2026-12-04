#!/bin/bash
# One benchmark run:   bash scripts/bench.sh TAG [wall_mcore.bench flags...]
#   -> results/TAG.json (+ logs/bench_TAG.log); torchrun with one process unless BENCH_NPROC is set.
# VENV selects the environment (default ~/venvs/wallmcore; scripts/env.sh), e.g.
#   VENV=~/venvs/wallmcore214 bash scripts/bench.sh mcf_B4 --micro-batch-size 4 --global-batch-size 4 --cuda-graph full
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
TAG="$1"; shift
mkdir -p "$WXLM_ROOT/results" "$WXLM_ROOT/logs"
cd "$WXLM_ROOT"
"$VENV/bin/torchrun" --standalone --nproc_per_node="${BENCH_NPROC:-1}" \
    -m wall_mcore.bench --tag "$TAG" "$@" 2>&1 | tee "logs/bench_$TAG.log"
exit "${PIPESTATUS[0]}"
