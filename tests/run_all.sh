#!/bin/bash
# Every correctness check, in dependency order.  Each prints [PASS]/[FAIL] lines and exits non-zero on failure.
#   VENV=~/venvs/wallmcore bash tests/run_all.sh          all checks that the selected torch supports
#   VENV=~/venvs/wallmcore bash tests/run_all.sh quick    data unit tests + environment kernels only (no model)
# Logs go to logs/tests/.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/env.sh"
cd "$WXLM_ROOT"
mkdir -p logs/tests
TORCHRUN="$VENV/bin/torchrun --standalone --nproc_per_node=1"
status=0

step() {   # step NAME COMMAND...
    local name=$1; shift
    echo "=== $name  $(date +%H:%M:%S)"
    local t0=$SECONDS
    if timeout 1800 "$@" > "logs/tests/$name.out" 2>&1; then
        echo "    PASS  ($((SECONDS - t0)) s)  $(grep -c '^\[PASS\]' "logs/tests/$name.out") checks"
    else
        rc=$?
        echo "    FAIL  (exit $rc, $((SECONDS - t0)) s)"
        grep "^\[FAIL\]" "logs/tests/$name.out" | head -5 | cut -c1-220
        grep -A12 "Traceback" "logs/tests/$name.out" | tail -12 | cut -c1-220
        status=1
    fi
    sleep 3    # let the driver finish tearing down the previous process's context (WSL: "device not ready" otherwise)
}

PYTHON="${PYTHON:-$PY}"
step test_data "$PYTHON" tests/test_data.py
step smoke_env "$PYTHON" tests/smoke_env.py
step test_nvfp4_quant "$PYTHON" tests/test_nvfp4_quant.py
step test_nvfp4_study "$PYTHON" tests/test_nvfp4_study.py
if "$PYTHON" -c "import hif4_ops" >/dev/null 2>&1; then
    step test_hif4_ops "$PYTHON" tests/test_hif4_ops.py
    step test_hif4_training "$PYTHON" tests/test_hif4_training.py
else
    echo "=== test_hif4_ops / test_hif4_training SKIPPED (hif4_ops not built for $VENV)"
fi
if "$PYTHON" -c "import hif8_ops" >/dev/null 2>&1; then
    step test_hif8_ops "$PYTHON" tests/test_hif8_ops.py
else
    echo "=== test_hif8_ops SKIPPED (hif8_ops not built for $VENV)"
fi
[ "$1" = "quick" ] && exit $status

GRAPH=(manual)
$PY -c 'import sys, torch; v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]); sys.exit(0 if v >= (2, 14) else 1)' 2>/dev/null \
    && GRAPH+=(full)                                                       # FullCudaGraphWrapper needs torch >= 2.14
step smoke_model_eager $TORCHRUN tests/smoke_model.py --synthetic
for g in "${GRAPH[@]}"; do
    step "smoke_graph_$g" $TORCHRUN tests/smoke_model.py --synthetic --cuda-graph "$g"
done
step parity_fp32_grad $PY tests/parity.py --dtype fp32 --grad
step parity_bf16_grad $PY tests/parity.py --dtype bf16 --grad
for g in "${GRAPH[@]}"; do
    step "graph_check_$g" $TORCHRUN tests/graph_check.py --cuda-graph "$g"
done
for dt in fp32 bf16; do   # TP = 1 vs 2 on one shared GPU (gloo)
    step "tp_${dt}_tp1" $PY tests/tp_check.py --run --tensor-model-parallel-size 1 --dtype $dt --out "logs/tests/tp_${dt}_tp1.pt"
    step "tp_${dt}_tp2" "$VENV/bin/torchrun" --standalone --nproc_per_node=2 tests/tp_check.py --run --tensor-model-parallel-size 2 --dtype $dt --out "logs/tests/tp_${dt}_tp2.pt"
    step "tp_${dt}_compare" $PY tests/tp_check.py --compare "logs/tests/tp_${dt}_tp1.pt" "logs/tests/tp_${dt}_tp2.pt"
done
echo "=== all checks done $(date +%H:%M:%S): $([ $status -eq 0 ] && echo ALL PASSED || echo FAILURES -- see logs/tests/)"
exit $status
