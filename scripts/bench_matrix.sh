#!/bin/bash
# The benchmark matrix of the paper, one experiment per argument (sequential runs with cool-downs, so thermal
# drift hits every configuration equally):
#     bash scripts/bench_matrix.sh E1 E2 E1F E8F E3 E4 E5 E7 [E5F]
# Result names are the paper's (results/<tag>.json):  mce = eager,  mcg = manual CUDA graph (torch 2.10),
# mcf = Megatron-Core FullCudaGraphWrapper (torch >= 2.14),  mfo = full graph + optimizer graph,
# mcf8 / mcb8 = fp8 delayed / block scaling,  mc_muon = Muon.  analysis/make_figures.py and
# analysis/gen_numbers.py read these files.
# Knobs:  VENV   environment (E1F / E5F need VENV=~/venvs/wallmcore214; scripts/build_env.sh 2.14.1)
#         TAGSUF appended to every tag (e.g. _t214 for measurements in the torch 2.14 environment)
#         FORCE=1 re-run tags whose result exists      WARMUP / STEPS / PROF  benchmark protocol
#         COOL   seconds between runs
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$WXLM_ROOT"
W="${WARMUP:-8}"; S="${STEPS:-30}"; P="${PROF:-2}"
COOL="${COOL:-20}"

run() {   # run TAG [flags...]
  local tag="$1${TAGSUF}"; shift
  if [ -f "results/$tag.json" ] && [ -z "$FORCE" ]; then echo "skip $tag"; return; fi
  echo "=== $(date +%H:%M:%S) $tag"
  timeout 1500 bash scripts/bench.sh "$tag" "$@" --warmup "$W" --steps "$S" --prof-steps "$P" > "logs/matrix_$tag.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then   # no orphan holding GPU memory
    pkill -f "[t]orchrun --standalone"; pkill -f "[w]all_mcore.bench"; sleep 8
  fi
  echo "    exit=$rc $(grep -E "^\[$tag\] (phaseA|OOM)" "logs/matrix_$tag.out" | cut -c1-200)"
  sleep "$COOL"
}

for E in "$@"; do
case $E in
E1)   # S1: the LIBERO recipe (256px, 2 views): micro-batch sweep without gradient accumulation
  for Bz in 1 2 4 8; do for r in 1 2 3; do
    run mce_B${Bz}_r$r --micro-batch-size $Bz --global-batch-size $Bz
    run mcg_B${Bz}_r$r --micro-batch-size $Bz --global-batch-size $Bz --cuda-graph manual
  done; done
  for r in 1 2 3; do   # the exact recipe: micro-batch 4, 4 micro-batches (global batch 16)
    run mce_B4a4_r$r --micro-batch-size 4 --global-batch-size 16
  done ;;
E2)   # S2: visual-token pressure: 448px (x4 ViT patches, x2.6 LM tokens per view) and 336px
  for res in 448 336; do for Bz in 1 2 4; do for r in 1 2; do
    run mce_${res}_B${Bz}_r$r --micro-batch-size $Bz --global-batch-size $Bz --resolution $res
    run mcg_${res}_B${Bz}_r$r --micro-batch-size $Bz --global-batch-size $Bz --resolution $res --cuda-graph manual
  done; done; done
  for r in 1 2; do     # activation recomputation at the memory-heaviest point
    run mce_448_B4_sel_r$r  --micro-batch-size 4 --global-batch-size 4 --resolution 448 --recompute-granularity selective --recompute-modules core_attn,mlp
    run mce_448_B4_full_r$r --micro-batch-size 4 --global-batch-size 4 --resolution 448 --recompute-granularity full
  done ;;
E1F)  # S1 with Megatron-Core's full-iteration CUDA graph (fwd+bwd of ALL micro-batches through the DDP hook
      # path; torch >= 2.14 -> VENV=~/venvs/wallmcore214).  mfo = full graph + optimizer graph.
  for Bz in 1 2 4 8; do for r in 1 2 3; do
    run mcf_B${Bz}_r$r --micro-batch-size $Bz --global-batch-size $Bz --cuda-graph full
  done; done
  for r in 1 2 3; do   # the exact recipe (4 x accum 4): ONE graph for the whole forward-backward
    run mcf_B4a4_r$r --micro-batch-size 4 --global-batch-size 16 --cuda-graph full
  done
  for r in 1 2 3; do   # + the optimizer step in a graph
    run mfo_B4_r$r --micro-batch-size 4 --global-batch-size 4 --cuda-graph full --optimizer-cuda-graph
  done ;;
E5F)  # training parity with the full-iteration graph (same data order / seeds as E5)
  for seed in 10222 7 99; do
    run mcf_tr_s$seed --micro-batch-size 4 --global-batch-size 16 --cuda-graph full --warmup 0 --steps 0 --train-steps 400 --seed $seed
  done ;;
E8F)  # fp8 end-to-end (torch 2.10 env, TE fp8 GEMMs on the prefix stream + ViT linears, eager static shapes).
      # bench/fp8_micro.py says fp8 needs token counts that are multiples of 16 and gives 2.4-2.7x on the
      # model's GEMMs -> measure where the step is compute-bound (448px) and where it is not.
  for r in 1 2; do
    run mce_B4s_r$r       --micro-batch-size 4 --global-batch-size 4 --static-shapes
    run mcf8_B4_r$r       --micro-batch-size 4 --global-batch-size 4 --fp8
    run mce_448_B4s_r$r   --micro-batch-size 4 --global-batch-size 4 --resolution 448 --static-shapes
    run mcf8_448_B4_r$r   --micro-batch-size 4 --global-batch-size 4 --resolution 448 --fp8
    run mcb8_448_B4_r$r   --micro-batch-size 4 --global-batch-size 4 --resolution 448 --fp8 --fp8-recipe block
    run mce_448_B8s_r$r   --micro-batch-size 8 --global-batch-size 8 --resolution 448 --static-shapes
    run mcf8_448_B8_r$r   --micro-batch-size 8 --global-batch-size 8 --resolution 448 --fp8
  done ;;
E3)   # S3: mixed-length prompts (every 2nd sample a 2x / 4x prompt): batch-max padding wastes the difference,
      # THD packing only sees real tokens.  Throughput-only emulation (--stretch-prompt).
  for mix in 2 4; do for r in 1 2; do
    run mce_mix${mix}x_r$r --micro-batch-size 4 --global-batch-size 4 --stretch-prompt 1,$mix
    run mcg_mix${mix}x_r$r --micro-batch-size 4 --global-batch-size 4 --stretch-prompt 1,$mix --cuda-graph manual
  done; done ;;
E4)   # S4: Muon on the matrices + AdamW elsewhere
  for r in 1 2 3; do
    run mc_muon_r$r --micro-batch-size 4 --global-batch-size 4 --optimizer muon
  done ;;
E5)   # training parity / time-to-loss at the exact recipe (micro-batch 4 x 4 micro-batches = global batch 16)
  for seed in 10222 7 99; do
    run mce_tr_s$seed --micro-batch-size 4 --global-batch-size 16 --warmup 0 --steps 0 --train-steps 400 --seed $seed
  done
  run mc_muon_tr --micro-batch-size 4 --global-batch-size 16 --warmup 0 --steps 0 --train-steps 400 --optimizer muon ;;
E7)   # depth trend L in {1, 2, 4} -> per-layer cost, extrapolation to the full depth
  for L in T1 T2; do for r in 1 2; do
    run mce_${L}_r$r --micro-batch-size 4 --global-batch-size 4 --ckpt weights/wall-oss-0.5-$L
    run mcg_${L}_r$r --micro-batch-size 4 --global-batch-size 4 --ckpt weights/wall-oss-0.5-$L --cuda-graph manual
  done; done ;;
*)    echo "unknown experiment $E (E1 E2 E1F E5F E8F E3 E4 E5 E7)"; exit 1 ;;
esac
done
echo "=== matrix done $(date +%H:%M:%S)"
