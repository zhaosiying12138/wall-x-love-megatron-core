# wall-x-love-mcore

**Training [wall-oss-0.5](https://huggingface.co/x-square-robot/wall-oss-0.5) on [Megatron-Core](https://github.com/NVIDIA/Megatron-LM): the FSDP2 + DMuon training substrate replaced by plain data parallelism and Megatron-Core blocks, with a controlled single-GPU measurement against the upstream trainer.**

This is a personal, independent project. It is not affiliated with, endorsed by, or supported by the authors of
wall-oss-0.5 / wall-x or by NVIDIA.

## Table of contents

- [What this is](#what-this-is)
- [Features](#features)
- [Headline numbers](#headline-numbers)
- [Repository layout](#repository-layout)
- [Megatron-Core and TransformerEngine features used](#megatron-core-and-transformerengine-features-used)
- [Requirements](#requirements)
- [Setup](#setup)
- [Training](#training)
- [Tests](#tests)
- [Benchmarks and the paper's numbers](#benchmarks-and-the-papers-numbers)
- [The baseline measurements](#the-baseline-measurements)
- [Troubleshooting](#troubleshooting)
- [Scope and limitations](#scope-and-limitations)
- [Acknowledgments and citations](#acknowledgments-and-citations)
- [License](#license)

## What this is

wall-oss-0.5 is a 4.16B-parameter vision-language-action (VLA) model of the π0 family. Its released training
code, [wall-x](https://github.com/X-Square-Robot/wall-x), trains it with PyTorch FSDP2 plus a distributed Muon
optimizer. This repository removes that dependence on FSDP2 and DMuon, goes back to plain data parallelism
(Megatron-Core's `DistributedDataParallel`: bf16 parameters, fp32 gradient buffers) and re-implements the
*training substrate* of the model with Megatron-Core blocks (mcore 0.20.1, TransformerEngine kernels)
**without changing the model semantics**. The reason: parameter sharding and a distributed Muon address
multi-node scale, while in single-GPU, small-batch fine-tuning there is nothing to shard yet the fp32
master-parameter and per-step cast costs remain, and Muon's cost scales with the parameter count, not with the
number of tokens; with whole parameters and fixed gradient buffers, the whole iteration (gradient accumulation
included) can be captured by one CUDA graph. The repository then measures what that buys on a single RTX 5090
Laptop GPU (24 GB): step time, kernel launches, memory, and whether the training loss still matches.

Everything is measured inside the wall-oss-0.5 setting on a budget: a **depth-truncated proxy** (the released
checkpoint's first LM layers 0–3 and ViT blocks 0,1,2,7, full widths, everything trainable; 0.79B parameters in
the checkpoint, 783.9M in the port, whose embedding table is cut to the tokenizer vocabulary) fine-tuned on
LIBERO with the upstream recipe.

The companion paper (Chinese) is published separately and is not part of this repository; every number in it is
generated from `results/` by the scripts in `analysis/`.

## Features

- **The model, unchanged.** The three parts of wall-oss-0.5 — the Qwen2.5-VL vision tower (windowed attention
  with 2-D RoPE, 2 × 2 patch merger), the mixture-of-transformers language model (a VL expert and an action
  expert with one joint attention per layer, M-RoPE) and the flow-matching head — rebuilt from Megatron-Core /
  TransformerEngine blocks and checked operator by operator against the upstream model, in fp32 and bf16, with
  gradients. The flow-matching head itself is the upstream `ActionProcessor`, reused verbatim.
- **Packed joint attention.** The upstream mask of the joint attention is exactly THD `padding_causal`, so one
  `TEDotProductAttention` call per layer serves both experts: no host synchronisation, no data-dependent control
  flow and no S × S mask matrix in the forward.
- **Three execution modes.** eager; `--cuda-graph manual` (one micro-batch captured with `torch.cuda.graph`,
  torch 2.10); `--cuda-graph full` (Megatron-Core's `FullCudaGraphWrapper`: forward, backward and gradient
  accumulation of all micro-batches in one graph, torch ≥ 2.14).
- **Optimizers.** AdamW everywhere, or Megatron-Core's native Muon on the matrices with AdamW on the rest; the
  optimizer step can be captured in a CUDA graph as well.
- **Tensor parallelism.** Attention heads and KV groups, every linear layer and the vocabulary are split over the
  TP ranks; the checkpoint is sliced per rank. Verified numerically at TP = 2.
- **fp8 GEMMs.** TransformerEngine fp8 (delayed scaling or block scaling) for the prefix stream and the vision
  tower.
- **Activation recomputation.** Whole-layer, or selective (the attention core).
- **Sequence packing.** Exact THD shapes, or a static token budget (what CUDA graphs and fp8 need).
- **Recipe-driven configuration.** One upstream `TrainConfig` YAML holds the model, data and optimizer settings;
  the command-line flags override it and carry Megatron-LM's names.
- **Checkpoint tools.** Depth truncation of the released checkpoint (variants T4, T2, T1) and TP-aware loading.
- **Measurement, analysis and tests.** A benchmark harness with a fixed measurement protocol, the experiment
  matrix of the study, an analysis pipeline that regenerates every table, figure and number from `results/`, and
  a test suite for data, kernels, model, parity, CUDA graphs and tensor parallelism.

## Headline numbers

Median step time per optimizer step on one RTX 5090 Laptop GPU, LIBERO recipe (256 px, two camera views),
medians of 3 repeats. `wall-x` = the upstream trainer, as shipped.

| micro-batch | wall-x (FSDP2 + AdamW) | Megatron-Core eager | Megatron-Core + CUDA graph | speed-up |
|---:|---:|---:|---:|---:|
| 1 | 138.3 ms | 98.9 ms | 73.2 ms | 1.89× |
| 2 | 146.9 ms | 104.2 ms | 83.7 ms | 1.76× |
| 4 | 170.0 ms | 118.0 ms | 105.5 ms | **1.61×** |
| 8 | 232.6 ms | 171.7 ms | 159.0 ms | 1.46× |
| recipe: 4 × accum 4 | 500.6 ms | 323.6 ms | — | 1.55× |

torch 2.10.0, graph = `--cuda-graph manual`. On torch 2.14.1, where Megatron-Core's own
`FullCudaGraphWrapper` (`--cuda-graph full`) is available, the recipe (4 micro-batches × 4) runs as **one**
graph in 317.7 ms vs 578.9 ms for wall-x (1.82×).

Read [Scope and limitations](#scope-and-limitations) before quoting any of this. The gains shrink as the step
becomes compute-bound (≈1.3× at the full 36-layer depth, extrapolated), sequence packing buys nothing on a
single-embodiment dataset (1.25 % padding), and Muon costs ≈410 ms per step in both frameworks (2.4× AdamW for
wall-x, 3.5× for Megatron-Core, whose AdamW step is faster). All numbers come from **one GPU and a
depth-truncated proxy**.

## Repository layout

```
wall_mcore/            the training framework (Python package wall_mcore)
  arguments.py           command-line flags, named like Megatron-LM where a setting exists there
  initialize.py          torch.distributed + Megatron-Core parallel state
  data.py                the recipe, the (upstream) data pipeline, collated batch -> packed THD model inputs
  model.py               the model on Megatron-Core blocks, and model_provider()
  converter.py           released checkpoint -> this model's parameter layout (TP-aware)
  training.py            get_model / get_optimizer / forward_step / loss_func / train_step / Trainer
  train.py, bench.py     the training CLI and the benchmark CLI
  harness.py             the measurement protocol of the benchmark
tests/                 correctness checks (tests/run_all.sh runs all of them)
scripts/               environment, data and checkpoint preparation, benchmark matrix
bench/                 four micro-benchmarks: GEMM calibration, padding statistics, gradient-accumulation
                       precision, fp8 GEMM micro
analysis/              results/*.json -> every table, figure and number of the paper (written to paper/tables
                       and paper/figs, which the scripts create)
configs/libero_t4.yaml the recipe (upstream TrainConfig schema)
results/               result JSONs of the study (incl. the baseline runs) + evidence logs
requirements/          exact package lists + environment manifests of the two tested torch versions
```

## Megatron-Core and TransformerEngine features used

Megatron-Core (0.20.1) is used as a library only (`megatron.core`, no `megatron.training`); the package is laid
out like `megatron.training` and calls it the way Megatron-LM's `training.py` does. Every interface below is
called from `wall_mcore/`.

| group | interface | used for |
|---|---|---|
| model blocks | `MegatronModule`, `TransformerConfig` | base class, and the one config every block reads (RMSNorm, SwiGLU, bf16, TP size, recompute, M-RoPE section) |
| | `TELayerNormColumnParallelLinear`, `TERowParallelLinear` | Megatron-Core's TransformerEngine linear wrappers (column / row TP split): QKV projections and MLP fc1 with its norm; output projections and MLP fc2 |
| | `MLP`, `MLPSubmodules` | gated SwiGLU MLP built from the two linears, fused bias + activation |
| | `TEDotProductAttention` | THD varlen attention: `padding_causal` for the LM's joint attention, `padding` for the ViT windows and the full image |
| | `PackedSeqParams` | THD sequence boundaries (`cu_seqlens`, `max_seqlen`): LM, ViT window, ViT full image |
| | `TENorm` | RMSNorm: the final norm of each expert, the ViT `ln_q` |
| | `MultimodalRotaryEmbedding` | M-RoPE of the LM, section [16, 24, 24] |
| | `VocabParallelEmbedding`, `vocab_parallel_cross_entropy` | TP-sharded token embedding shared with the output head; cross entropy on labelled tokens |
| | `init_method_normal`, `scaled_init_method_normal` | Megatron-Core's initialisers (only randomly initialised parameters) |
| parallel state | `parallel_state` | `initialize_model_parallel`, TP / DP rank and world size; the data loader is sharded over DP ranks only |
| | `model_parallel_cuda_manual_seed` | TP RNG tracker; `use_cudagraphable_rng` for graph capture |
| | `DistributedDataParallel`, `DistributedDataParallelConfig` | one fp32 `main_grad` buffer per parameter, `no_sync`, bucketed reduction (`overlap_grad_reduce` and the distributed optimizer are off) |
| | `finalize_model_grads` | gradient sync across data-parallel ranks |
| | tensor parallelism (`--tensor-model-parallel-size`) | heads, KV groups, linears and vocabulary split over TP; checkpoint sliced per rank; Muon with `muon_tp_mode="duplicated"` (checked at TP = 2 on one GPU) |
| training loop | `get_forward_backward_func` (`forward_backward_no_pipelining`) | the forward-backward schedule and its `forward_step` / `loss_func` hooks |
| | `FullCudaGraphWrapper` | the whole schedule in one CUDA graph, gradient accumulation included (torch ≥ 2.14) |
| | `get_megatron_optimizer`, `OptimizerConfig` | AdamW (`Float16OptimizerWithFloat16Params` + `FusedAdam`); Muon (`TensorParallelMuon`, chained with AdamW); routing by parameter tags |
| | `optimizer_cuda_graph` | optimizer step in a graph too (no gain on this model) |
| | `recompute_granularity`, `recompute_modules` | full (whole layer) and selective (`core_attn`) activation recomputation |
| TransformerEngine 2.21 | `LayerNormLinear`, `Linear`, `RMSNorm` | fused norm + GEMM, GEMM, RMSNorm (through the wrappers above) |
| | `DotProductAttention` | THD attention kernels; backend by `NVTE_BACKEND` / `--attention-backend` (FlashAttention-2 by default on the tested GPU) |
| | fused bias + SwiGLU | `bias_activation_fusion` |
| | `fp8_autocast` with `DelayedScaling` / `Float8BlockScaling` | fp8 GEMMs of the prefix stream and the ViT linears |

Not used: sequence parallelism (flag only, untested), pipeline / context / expert parallelism (not wired), the
distributed optimizer, `HybridDeviceOptimizer`, Megatron-Core's distributed checkpointing, and the fusion
switches `masked_softmax_fusion`, `persist_layer_norm`, `gradient_accumulation_fusion`, `apply_rope_fusion`
(all off). The `mlp` entry of `--recompute-modules` is accepted but has no effect here: Megatron-Core's own
`TransformerLayer` handles it, and this port's layers are custom modules.

## Requirements

* One CUDA GPU with ≥ 24 GB memory. Everything was measured on an RTX 5090 Laptop (sm_120); the kernels
  (TransformerEngine, flash-attn) are compiled for the GPU's compute capability (`CUDA_ARCH`, default 120).
* Linux (developed in WSL2 Ubuntu), a CUDA 13 toolkit (`nvcc`; 13.3 was used), a C++ compiler,
  [uv](https://docs.astral.sh/uv/).
* Python 3.12. Two environments were tested: **torch 2.10.0** (main environment) and **torch 2.14.1** (needed
  for `--cuda-graph full`, which relies on `torch.autograd.graph.set_override_stale_capture_stream`).
* Software: Megatron-Core 0.20.1, TransformerEngine 2.21.0, flash-attn 2.8.3, `emerging-optimizers` 0.3.0
  (Megatron-Core's Muon backend), LeRobot v0.4.4, and the upstream wall-x checkout (data pipeline + reference model).
* Data: LIBERO-10 in LeRobot format (0.6 GB) and the released wall-oss-0.5 checkpoint (8.3 GB; the three
  truncated variants built from it take 3.5 GB).
* Disk and time: about 8 GB per environment. `scripts/build_env.sh` took about 7 minutes for torch 2.10 and
  14 minutes for torch 2.14 (which compiles flash-attn from source) on the machine above.

## Setup

All scripts are run from the repository root. `scripts/env.sh` holds the environment variables (it is sourced
by every script): `VENV` selects the virtual environment (default `~/venvs/wallmcore`; `~/venvs/wallmcore214`
is torch 2.14), `WALLX_ROOT` the upstream checkout, and it puts the selected environment first on `PATH`. For
commands written with a plain `python` / `torchrun`, source it in the same shell first:

```bash
source scripts/env.sh                        # torch 2.10 environment
# export VENV=~/venvs/wallmcore214; source scripts/env.sh    # the torch 2.14 one (--cuda-graph full)
```

### 1. Clone this repository

```bash
git clone https://github.com/zhaosiying12138/wall-x-love-megatron-core.git
cd wall-x-love-megatron-core
```

### 2. Upstream checkout

The data pipeline (dataset, processors, collator), the flow-matching head and the reference model of the parity
test come from the upstream project, used read-only through `PYTHONPATH`:

```bash
git clone https://github.com/X-Square-Robot/wall-x.git ~/codebase/wall-x
git -C ~/codebase/wall-x checkout 7b0ca33          # the commit the study was measured with
```

### 3. Build the environment

```bash
bash scripts/build_env.sh                # torch 2.10.0 -> ~/venvs/wallmcore
bash scripts/build_env.sh 2.14.1         # torch 2.14.1 -> ~/venvs/wallmcore214 (--cuda-graph full), optional
```

The script creates the venv with `uv`, installs the pinned wheels of `requirements/torch-2.10.txt` (or
`torch-2.14.txt`), compiles TransformerEngine's torch binding (and flash-attn for torch 2.14), and installs
Megatron-Core, the Muon backend, LeRobot v0.4.4 (`vendor/lerobot`) and this package. `requirements/*.manifest.txt`
are the complete manifests of the environments the study was measured with.

### 4. Data

```bash
HF_ENDPOINT=https://hf-mirror.com bash scripts/prepare_data.sh     # HF_ENDPOINT is optional (a mirror)
```

Downloads `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot` (LIBERO-10, LeRobot v2.1), converts it to LeRobot
v3.0 and computes the normalization statistics with the upstream script. Result: `data/libero_10_no_noops` and
`data/libero_10_no_noops_norm_stats.json`, the paths of `configs/libero_t4.yaml`. The conversion step runs
LeRobot's converter with a throwaway PyAV 19 overlay (the pinned PyAV 13 lacks one API it needs).

### 5. Checkpoint

```bash
huggingface-cli download x-square-robot/wall-oss-0.5 --local-dir ~/weights/wall-oss-0.5
python scripts/prepare_checkpoint.py --src ~/weights/wall-oss-0.5 --variant all     # T4, T2, T1 -> weights/
```

`prepare_checkpoint.py` slices the released checkpoint by depth (widths untouched) in the upstream layout and
adds a seeded `propri_proj` matrix that the release does not ship. The slice is lossless and composes: cutting
T4 again down to T1 reproduces the T1 cut made from the release bit for bit. `weights/wall-oss-0.5-T4` is the
default model; `--ckpt weights/wall-oss-0.5-T1` / `-T2` select the shallower variants of the depth experiment.

### 6. Run the tests

```bash
bash tests/run_all.sh            # everything the selected torch supports
bash tests/run_all.sh quick      # data unit tests + kernel sanity only (no model, ~1 minute)
```

## Training

```bash
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 \
    --out runs/libero_t4.json --save runs/libero_t4.pt
```

One process, one optimizer step per iteration: zero gradients → Megatron-Core's forward-backward schedule over
all micro-batches → `finalize_model_grads` → `optimizer.step()` → LR schedule, exactly Megatron-LM's
`train_step` order. It prints the loss and step time every `--log-interval` iterations and records loss,
gradient norm, learning rate and step time of every iteration in `--out`. `--save` stores the trained weights
in this port's parameter layout (there is no converter back to the upstream layout). Training always starts
from the truncated checkpoint given by `--ckpt`; there is no resume option. The learning rate follows the
recipe (AdamW, lr 5e-5, 1000 warm-up steps, cosine decay).

Common variants (see the flags below):

```bash
# the whole iteration — 4 micro-batches, gradient accumulation included — as one CUDA graph (torch 2.14)
export VENV=~/venvs/wallmcore214; source scripts/env.sh
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train --cuda-graph full \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4_full.json

# Muon on the matrices, AdamW everywhere else
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train --optimizer muon \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4_muon.json

# tensor parallelism over two GPUs (verified only with two ranks emulated on one GPU, see Scope and limitations)
torchrun --standalone --nproc_per_node=2 -m wall_mcore.train --tensor-model-parallel-size 2 \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4_tp2.json
```

### Flags

Model, data and optimizer hyper-parameters come from the recipe (`--config`, upstream `TrainConfig` schema);
flags override or add to it. Where Megatron-LM has a setting, the flag carries its name.

| flag | default | meaning |
|---|---|---|
| `--config PATH` | `configs/libero_t4.yaml` | recipe |
| `--ckpt DIR` | `weights/wall-oss-0.5-T4` | depth-truncated checkpoint; the model depth is read from it |
| `--micro-batch-size N` | recipe (4) | samples per forward pass |
| `--global-batch-size N` | recipe (16) | samples per optimizer step = micro-batch × micro-batches × data-parallel size |
| `--train-iters N` | 1000 | optimizer steps (`train` only) |
| `--lr`, `--weight-decay`, `--clip-grad` | recipe | optimizer hyper-parameters |
| `--optimizer {adam,muon}` | `adam` | AdamW everywhere, or Muon on the matrices + AdamW elsewhere |
| `--muon-lr` | 0.004 | Muon learning rate (Megatron-Core scales a step by lr·√max(m, n)) |
| `--tensor-model-parallel-size N` | 1 | tensor parallelism |
| `--sequence-parallel` | off | sequence parallelism together with TP (flag only; untested) |
| `--recompute-granularity {selective,full}` | off | activation recomputation; with `selective`, `--recompute-modules core_attn,mlp` (only `core_attn` takes effect in this port) |
| `--attention-backend {auto,flash,fused,unfused}` | `auto` | TransformerEngine attention backend |
| `--bf16-grads` | off | bf16 gradient buffers instead of fp32 |
| `--fp8`, `--fp8-recipe {delayed,block}` | off, `delayed` | fp8 GEMMs for the prefix stream and the ViT linears (eager, static shapes) |
| `--cuda-graph {manual,full}` | eager | `full`: Megatron-Core `FullCudaGraphWrapper` around the whole forward-backward (torch ≥ 2.14); `manual`: `torch.cuda.graph` around one micro-batch (torch 2.10) |
| `--optimizer-cuda-graph` | off | capture the optimizer step in a graph too |
| `--static-shapes`, `--token-budget N` | off, probed | pad every batch to a fixed token budget (CUDA graphs and fp8 need it) |
| `--distributed-backend {auto,nccl,gloo}`, `--shared-gpu` | `auto` | `gloo` + `--shared-gpu`: several ranks on ONE GPU (TP emulation) |
| `--seed N` | 1234 | seed of the model-parallel RNG and of the data order |
| `--resolution`, `--action-horizon`, `--num-workers` | recipe | data overrides |
| `--stretch-prompt 1,2` | off | scenario emulation: every 2nd sample gets a 2× prompt (throughput only) |

## Tests

`tests/run_all.sh` runs them in order; each prints `[PASS]`/`[FAIL]` lines with its thresholds and exits
non-zero on failure. Logs go to `logs/tests/`.

| script | verifies |
|---|---|
| `test_data.py` | CPU, against the upstream code: M-RoPE position ids and the ViT window index / 2-D positions are element-wise equal to the reference; packed batches are a bijection of the valid tokens; static-shape batches keep their shapes; the prompt-stretch emulation only inserts text |
| `smoke_env.py` | the kernels: TransformerEngine fused layers and attention (every backend) and flash-attn's varlen kernel against fp32 references |
| `smoke_model.py` | end to end: checkpoint fully loaded (110 tensors, 783,891,712 parameters), AdamW and Muon steps change the parameters with finite loss / gradient norm, the LR schedule runs — eager and with `--cuda-graph`; Muon routes matrices to Muon and the rest to AdamW |
| `parity.py` | the port against the upstream model on real LIBERO batches: image embeddings, hidden states, flow loss and gradients. fp32: relative error ≤ 2e-3 (hidden states), gradient cosine ≥ 0.99999; bf16: ≤ 2e-2, ≥ 0.9995 |
| `graph_check.py` | both CUDA-graph modes against the eager path with the same flow-matching noise: flow loss and every parameter's fp32 gradient (cosine ≥ 0.9999) |
| `tp_check.py` | TP = 1 vs TP = 2 on one GPU (gloo): fp32 relative error ≤ 1e-3, bf16 ≤ 2e-2 |

## Benchmarks and the paper's numbers

```bash
bash scripts/bench.sh my_tag --micro-batch-size 4 --global-batch-size 4     # one run -> results/my_tag.json
bash scripts/bench_matrix.sh E1 E2 E3 E4 E5 E7 E8F                           # the paper's matrix, torch 2.10
VENV=~/venvs/wallmcore214 TAGSUF=_t214 bash scripts/bench_matrix.sh E1 E1F E5F   # torch 2.14 + full CUDA graph
bash scripts/bench_traces.sh                                                # profiler traces for the GPU-busy analysis
python bench/calib.py && python bench/pad_stats.py && python bench/grad_accum_precision.py && python bench/fp8_micro.py
python analysis/gen_numbers.py && python analysis/make_figures.py && python analysis/trace_busy.py
```

The measurement protocol (`wall_mcore/harness.py`): warm-up → phase A (per-step wall time, synchronised
every step) → phase B (back-to-back steps) → `torch.profiler` over a few steps → peak memory → `nvidia-smi`
telemetry throughout. A benchmark run writes one JSON per tag. `results/` holds the 275 result JSONs of the
study — the benchmark runs, the micro-benchmarks, the voided runs kept under `invalid/` and `pitfall/`, and
`e1_busy.json`, the per-run summary of the profiler traces — plus 22 re-measurement runs under `recheck/`. With
these files, `gen_numbers.py` and `make_figures.py` regenerate every table, figure and number of the paper
without re-running anything. The profiler traces themselves (about 100 MB) are not part of the repository:
`scripts/bench_traces.sh` records them and `analysis/trace_busy.py` recomputes `e1_busy.json` from them.

**GPU state matters when you re-measure.** The paper's numbers come from back-to-back runs under sustained
load. Re-measuring after a night of idle time and a system sleep showed two effects on this laptop: for the
first minutes every 256 px configuration was ≈13 % slower (eager 128–138 ms instead of 118 ms), and the
manual-graph step time is bimodal — ≈105 ms with the GPU memory clock at 14 GHz, ≈116 ms when the driver keeps
it at 11 GHz — while compute-bound points (448 px, micro-batch 8, fp8) were unaffected. Before comparing step
times, sample `nvidia-smi --query-gpu=clocks.mem,utilization.gpu -lms 200` next to the run, and compare the
kernel count per step (`bench.profile.kernel_launches_per_step`) with the study's JSON first.

| experiment | what it varies | result tags |
|---|---|---|
| `E1` | micro-batch 1/2/4/8, eager vs manual CUDA graph, the 4 × 4 recipe | `mce_B*`, `mcg_B*`, `mce_B4a4` |
| `E2` | visual tokens: 448 px and 336 px, recomputation variants | `mce_{448,336}_B*`, `mcg_*`, `mce_448_B4_{sel,full}` |
| `E1F` | `--cuda-graph full` (torch 2.14), `+ --optimizer-cuda-graph` | `mcf_B*`, `mcf_B4a4`, `mfo_B4` |
| `E3` | mixed-length prompts (every 2nd sample 2× / 4×) | `mce_mix*x`, `mcg_mix*x` |
| `E4` | Muon instead of AdamW | `mc_muon_r*`, `mc_muon_tr` |
| `E5` / `E5F` | training parity: 400 steps × 3 seeds at the exact recipe | `mce_tr_s*`, `mc_muon_tr`, `mcf_tr_s*_t214` |
| `E7` | depth T1 / T2 / T4 | `mce_T*`, `mcg_T*` |
| `E8F` | fp8 GEMMs, 256 px and 448 px | `mce_B4s`, `mcf8_*`, `mcb8_*`, `mce_*_B*s` |

## The baseline measurements

The `wall-x` numbers (tags `wx_*` in `results/`, and `results/logs/wallx_smoke_adamw.log`) were measured with
the upstream wall-x trainer as shipped, at the commit above, on the same truncated checkpoint and recipe. The
result files and logs are kept unchanged and `analysis/` reads them.

## Troubleshooting

* **`import torch` fails with `undefined symbol: ncclCommResume`** (torch 2.14 environment). `nvidia-nccl-cu12`
  and `nvidia-nccl-cu13` both install `libnccl.so.2`, and whichever is unpacked last wins; torch 2.14 needs the
  cu13 one. `scripts/build_env.sh` reinstalls `nvidia-nccl-cu13==2.30.7` after everything else — keep that order.
* **`import flash_attn` fails with `libcudart.so.12` not found.** A wheel linked against CUDA 12 came out of a
  cache. For torch 2.10 use the release wheel for CUDA 13 with the C++11 ABI (`build_env.sh` downloads it
  directly and installs it with `--no-cache`); there is no prebuilt wheel for torch 2.14, which is why that
  environment compiles flash-attn from source.
* **TransformerEngine's torch binding: "Remote end closed connection" while building, or `undefined symbol` at
  import.** The source distribution first downloads a wheel that was built for torch 2.9. Build it locally
  instead: `NVTE_PYTORCH_FORCE_BUILD=TRUE` together with `uv pip install --no-cache --reinstall
  --no-build-isolation`, as `scripts/build_env.sh` does.
* **`CUDA driver error: device not ready` or `Failed to create GPU mapping` on WSL2.** This is what running out
  of GPU memory looks like there, not a driver fault: lower the micro-batch size, or make sure the previous
  process has released its memory.
* **Step times about 13 % slower than the tables above.** GPU state: see *GPU state matters when you
  re-measure*. Check `clocks.mem` and the kernel count per step before suspecting the code.
* **`invalid usage` from NCCL with two ranks on one GPU.** NCCL refuses two ranks on one device; the same-GPU
  emulation of the tests needs `--distributed-backend gloo --shared-gpu`.

## Scope and limitations

* **One GPU.** No multi-GPU speed claim is made anywhere. Tensor parallelism is verified numerically (two ranks
  emulated on one GPU over gloo); sequence parallelism is exposed as a flag but untested; data parallelism
  beyond one process, pipeline parallelism and context parallelism are Megatron-Core features this port does not
  exercise.
* **Depth-truncated proxy.** 0.79B trainable parameters instead of 4.16B. Per-layer costs are measured and
  extrapolated; extrapolations are labelled as such in the paper.
* **One dataset, one recipe.** LIBERO-10 fine-tuning at 256 px. No policy-level evaluation (success rates):
  training parity is judged on the loss.
* Training saves weights in this port's layout only; there is no export back to the upstream checkpoint format.

## Acknowledgments and citations

This project stands on the released work of others and would not exist without it:

* **wall-oss-0.5 and wall-x** (X Square Robot) — the model, its training code and the data pipeline this
  repository builds on (Apache-2.0).
* **LIBERO** — *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning* (Bo Liu et al., 2023),
  and its LeRobot-format release `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`.
* **Megatron-Core / Megatron-LM** (NVIDIA) and **TransformerEngine**, **Megatron Emerging Optimizers** (Muon).
* **LeRobot** (Hugging Face), **flash-attn** (Tri Dao), **Qwen2.5-VL** (the vision-language backbone family),
  **PyTorch**.

Third-party licenses: [THIRD_PARTY.md](THIRD_PARTY.md).

If you use this repository in academic work, cite it as:

```bibtex
@software{wall_x_love_mcore,
  author  = {{wall-x-love-mcore contributors}},
  title   = {wall-x-love-mcore: training wall-oss-0.5 on Megatron-Core},
  year    = {2026},
  url     = {https://github.com/zhaosiying12138/wall-x-love-megatron-core},
  license = {GPL-3.0-or-later}
}
```

## Contributing

Issues and pull requests are welcome at the [issue tracker](https://github.com/zhaosiying12138/wall-x-love-megatron-core/issues).
This is a personal project maintained in spare time.

## License

GNU General Public License, version 3 or later — see [LICENSE](LICENSE). Copyright (c) 2026 the
wall-x-love-mcore contributors. The upstream components this repository imports keep their own licenses.
