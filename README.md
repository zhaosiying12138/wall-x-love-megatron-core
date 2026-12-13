# wall-x-love-mcore

**Building a general Megatron-Core training framework for modern Vision-Language-Action (VLA) models — implemented end-to-end on [wall-oss-0.5](https://huggingface.co/x-square-robot/wall-oss-0.5) as a concrete reference case, with controlled single-GPU benchmarks against [wall-x](https://github.com/X-Square-Robot/wall-x) (PyTorch FSDP2 + DMuon), single-GPU Gloo multi-rank TP/DP verification, and direct portability to multi-GPU clusters.**

This is a personal, independent project. It is not affiliated with, endorsed by, or supported by the authors of
wall-oss-0.5 / wall-x or by NVIDIA.

## Table of contents

- [Why rebuild a VLA training framework on Megatron-Core?](#why-rebuild-a-vla-training-framework-on-megatron-core)
- [Framework architecture above Megatron-Core (`wall_mcore/`)](#framework-architecture-above-megatron-core-wall_mcore)
- [Features](#features)
- [Headline numbers](#headline-numbers)
- [Repository layout](#repository-layout)
- [Megatron-Core and TransformerEngine features used](#megatron-core-and-transformerengine-features-used)
- [Requirements](#requirements)
- [Setup](#setup)
- [Training and scaling to multi-GPU clusters](#training-and-scaling-to-multi-gpu-clusters)
- [Tests](#tests)
- [Benchmarks and the paper's numbers](#benchmarks-and-the-papers-numbers)
- [NVFP4 low-precision VLA training diagnostics (`nvfp4/`)](#nvfp4-low-precision-vla-training-diagnostics-nvfp4)
- [The baseline measurements](#the-baseline-measurements)
- [Troubleshooting](#troubleshooting)
- [Scope and limitations](#scope-and-limitations)
- [Acknowledgments and citations](#acknowledgments-and-citations)
- [License](#license)

## Why rebuild a VLA training framework on Megatron-Core?

Modern VLA architectures — π0, openpi, GR00T, Wall-OSS, and other Qwen-VL/PaliGemma-based robot foundation models — share a demanding, non-GPT structure: a dynamic-resolution multi-view vision tower (2-D RoPE, interleaved windowed and global attention), a heterogeneous **Mixture-of-Transformers (MoT)** backbone where a wide VLM expert and a narrower continuous-action expert share one joint causal attention per layer, and an fp32 continuous flow-matching / diffusion action head. Yet while the LLM community overwhelmingly trains on NVIDIA **Megatron-Core**, open-source VLA stacks remain almost exclusively on PyTorch FSDP2 + accelerate.

Using X Square Robot's 4.16B-parameter **wall-oss-0.5** and its official FSDP2 + DMuon trainer (**wall-x**) as a concrete, fully measured reference case, this repository shows why the FSDP2 + DMuon substrate hits walls at **both ends** of real VLA workloads — and how rebuilding the training stack on Megatron-Core unlocks optimizations that are costly or impractical on stock FSDP2:

1. **Single-GPU / small-batch fine-tuning (where FSDP2 + DMuon is mismatched).** Parameter sharding (ZeRO-3) solves multi-node memory scale; on a single GPU or small-scale fine-tuning there is nothing to shard, yet per-layer and per-leaf `fully_shard` (including every RMSNorm and `ActionProcessor` leaf), fp32 master parameter storage with per-step casts to bf16, in-forward GPU→CPU syncs, per-layer `permute`/`unpermute` shuffles, and explicit `repeat_kv` flood the GPU with microsecond-scale kernels (2,671 launches/step, 72% < 10 µs) and leave it host-launch-bound. Meanwhile, Muon's Newton–Schulz orthogonalization scales with parameter matrix size (`≈ 20 · n² · m` FLOPs), not token count — at ~1k tokens/step it costs ~5× the forward+backward compute and slows both trainers to 2.4×–3.5× their AdamW baselines.
2. **Full-iteration CUDA Graph capture (including multi-microbatch gradient accumulation).** FSDP2's dynamic all-gather/reshard lifecycle and DTensor wrappers make whole-iteration CUDA graphs difficult. Moving back to Megatron-Core's plain `DistributedDataParallel` (fixed bf16 weights + pre-allocated contiguous fp32 `main_grad` buffers) and hoisting all data-dependent routing/index math out of `forward()` makes the entire forward–backward–accumulation schedule graph-capturable via `FullCudaGraphWrapper` (4 micro-batches × 4 accumulation steps in **one** graph on torch ≥ 2.14, lifting B=1 GPU busy ratio from 65% to 92%).
3. **Native TransformerEngine operator fusion & FP8 training.** Megatron-Core integrates directly with TransformerEngine for fused RMSNorm+GEMM (`LayerNormLinear`), fused bias+SwiGLU, mask-free THD variable-length attention (`TEDotProductAttention` — no `S × S` dense mask, no dependency on unreleased `flash_mask` packages), and drop-in **FP8 GEMMs** (`DelayedScaling` / `Float8BlockScaling`), which wall-x lacks entirely and which accelerate the compute-bound 448 px regime by another **1.32×–1.38×**.
4. **Multi-dimensional parallelism & activation partitioning beyond 1-D FSDP.** FSDP2 shards parameters across data-parallel ranks but **does not shard activations**; under high-resolution multi-view visual load (448 px, micro-batch 8), wall-x OOMs on 24 GB while Megatron-Core runs. Megatron-Core natively partitions attention heads, KV groups, linear layers, vocabulary, and intermediate activations along **Tensor Parallelism (TP)** — and provides the clean foundation for Sequence, Context, and Pipeline Parallelism (SP / CP / PP) as visual token counts and model sizes scale.
5. **Higher-precision gradient accumulation & unified optimizer tooling.** Megatron DDP accumulates bf16 gradients into contiguous fp32 `main_grad` buffers (2.4× / 6.6× / 24× lower accumulation error across K = 4 / 16 / 64 micro-batches than bf16 accumulation), paired with single global `clip_grad_norm`, selective activation recomputation, and TP-aware native Muon (`TensorParallelMuon`).

**Single-GPU microscope + Gloo multi-GPU verification + cluster portability.** All timing benchmarks here run on one **RTX 5090 Laptop (24 GB)** using a full-width, depth-truncated proxy (LM layers 0–3, ViT blocks 0,1,2,7; 0.79B checkpoint / 783.9M port parameters, all trainable) on the upstream LIBERO recipe — isolating substrate efficiency, kernel fusion, CUDA graphs, FP8, sequence packing, and optimizer arithmetic without network noise. Because the codebase is written end-to-end to Megatron-LM's standard distributed contracts, we also verify **TP = 2 and DP = 2** mechanics, memory sharding (14.22 → 7.56 GiB/rank vs. 8.08 GiB for wall-x FSDP2), and numerical parity (fp32 relative error ≤ 8.1e-5) using two processes on the same GPU over **Gloo** (`--distributed-backend gloo --shared-gpu`, since NCCL refuses two ranks on one device). Deploying the exact same code on a real multi-GPU / multi-node cluster only requires dropping the shared-GPU Gloo flags to use default **NCCL** — no model or loop rewrite needed. No multi-GPU speed-up numbers are claimed from single-GPU runs.

The companion paper (Chinese, 28 pages) is published separately and is not part of this repository; every number in it is generated from `results/` by the scripts in `analysis/`.

## Framework architecture above Megatron-Core (`wall_mcore/`)

Megatron-Core (`0.20.1`) is used **purely as a library** (`megatron.core`, avoiding GPT-coupled `megatron.training`), while `wall_mcore/` (~1,900 lines across 9 modules) implements a reusable VLA training framework shaped like `megatron.training`. Every component is decoupled so the same blueprint applies to any heterogeneous VLA (vision tower + multi-expert transformer + continuous action head):

```
CLI / Recipe (arguments.py, configs/*.yaml)
   │   Task/data/hyper-params stay in YAML; system/parallel flags follow Megatron-LM CLI names
   ▼
Entrypoints (train.py | bench.py + harness.py)
   │   Production training CLI and controlled benchmark/profiler/telemetry harness share ONE Trainer
   ▼
Training Orchestrator (training.py)
   │   Megatron-LM 5-step loop: zero_grad_buffer -> forward_backward_func -> finalize_model_grads -> step -> LR
   │   Guards conflicting flags (fp8+graph, manual+accum>1), probes static token_budget, dispatches eager/manual/full
   ├──► initialize.py  : torch.distributed + parallel_state (TP/DP), cudagraphable RNG, DP-only data seeding,
   │                     Gloo _NoCoalesce + shared_gpu adapter for single-GPU multi-rank emulation
   ├──► data.py        : read-only bridge to upstream robotics data (LeRobot + PyAV shim); DP-only rank sharding
   │                     under TP; host-sync-free frontend precomputation (cached vit_indices, vectorised
   │                     rope_index_fast, exact THD pack_batch, static-budget / pad16 pack_batch_static)
   ├──► model.py       : WallOssMcore(MegatronModule) — VisionTower (VitBlock + Rope2D + 2x2 merger), dual-width
   │                     MoTLayer mapped to mask-free THD padding_causal attention, selective core_attn recompute,
   │                     scoped _fp8_ctx (prefix + ViT only), verbatim fp32 ActionProcessor, optimizer parameter tags
   └──► converter.py   : TP-aware safetensors loader — GQA/MHA QKV interleaving (qkv_gqa_to_mcore), 128-aligned ViT
                         MLP zero-padding (pad_mlp), col (stride=2 for SwiGLU)/row/vocab sharding & zero-padded vocab
```

How the framework's features interact cleanly across modules:
- **Zero-sync, graphable forward:** `data.py` computes every data-dependent index (`idx_p`, `idx_a`, `pk_p`, `pk_a`, `cu_all`, `vit_pos`, `win_idx`, `pos_p`, `pos_a`) once per batch, so `model.py` has zero GPU→CPU syncs and zero data-dependent control flow.
- **Exact mask-free joint attention:** Because each VLA sample places prefix tokens before action tokens, "causal prefix + action attends to all prefix and causally to itself" is mathematically identical to block-diagonal THD `AttnMaskType.padding_causal` over `cu_all` — and trailing static-budget dummy tokens sit in an isolated trailing document invisible to every real token.
- **TP + Data + Optimizer coordination:** `initialize.py` establishes TP/DP process groups and seeds data order by DP rank only; `data.py` temporarily maps `torch.distributed.get_rank`/`get_world_size` to DP coordinates while constructing the upstream loader so all TP ranks see identical batches; `converter.py` slices weights per TP rank (padding vocab to a multiple of 128 with zeroed tail rows); `model.py` tags `embed.weight` (`is_embedding_or_output_parameter=True`) and `patch_w` (`use_muon=False`) so `training.py`'s `ChainedOptimizer` routes matrices to Muon and non-matrices to AdamW with separate per-group LRs (`set_adamw_groups`) and `LambdaLRSchedule`.
- **Six-stage verification gate (`tests/run_all.sh`):** Data bijections (`test_data`) → TE/FA2 kernel sanity (`smoke_env`) → full load + optimizer routing (`smoke_model`) → fp32/bf16 operator-by-operator parity against upstream (`parity`) → same-noise CUDA-graph gradient parity (`graph_check`) → Gloo TP=2 numerical parity (`tp_check`).

## Features

- **The model, unchanged.** The three parts of wall-oss-0.5 — the Qwen2.5-VL vision tower (windowed + global attention with 2-D `Rope2D`, 2 × 2 patch merger), the Mixture-of-Transformers language model (2048-d VL expert and 1024-d action expert with one joint attention per layer, M-RoPE `[16, 24, 24]`), and the flow-matching head — rebuilt from Megatron-Core / TransformerEngine blocks and checked operator by operator against the upstream model, in fp32 and bf16, with gradients. The flow-matching head itself is the upstream `ActionProcessor`, reused verbatim in fp32.
- **Packed joint attention.** The upstream mask of the joint attention is exactly THD `padding_causal`, so one `TEDotProductAttention` call per layer serves both experts: no host synchronisation, no data-dependent control flow, and no `S × S` mask matrix in `forward()`.
- **Three execution modes.** `eager`; `--cuda-graph manual` (one micro-batch captured with `torch.cuda.graph`, torch 2.10); `--cuda-graph full` (Megatron-Core's `FullCudaGraphWrapper`: forward, backward, and gradient accumulation of all micro-batches in one graph, torch ≥ 2.14).
- **Optimizers.** AdamW everywhere (`FusedAdam`), or Megatron-Core's native `TensorParallelMuon` on 2-D matrices chained with AdamW on the rest; optional `--optimizer-cuda-graph`.
- **Tensor parallelism & Gloo single-GPU emulation.** Attention heads and KV groups, every linear layer, and the vocabulary are split over TP ranks; checkpoints are sliced per rank. Verified numerically at TP = 2 on one GPU over Gloo; switches to NCCL for multi-GPU runs without code changes.
- **Scoped fp8 & NVFP4 GEMMs.** TransformerEngine fp8 (`DelayedScaling` or `Float8BlockScaling`) and Blackwell **NVFP4** (`--nvfp4`: `NVFP4BlockScaling` with unbiased stochastic rounding + 2D `16×16` weight microscaling, explicit multi-microbatch weight caching, and `Tp_bud % 32 == 0` static shapes compatible with `--cuda-graph full`) applied to the prefix stream and ViT linears while keeping attention, the short action stream, the merger, and the fp32 action head in their native precision.
- **Activation recomputation.** Whole-layer (`full`, `uniform`), or selective (`core_attn`).
- **Sequence packing.** Exact THD shapes, or static token budgets (with `pad16` alignment for fp8).
- **Recipe-driven configuration.** One upstream `TrainConfig` YAML holds model, data, and optimizer settings; CLI flags override it using Megatron-LM's names.
- **Checkpoint tools, benchmark harness & full analysis pipeline.** Depth truncation (`T4`, `T2`, `T1`) with seeded `propri_proj`, controlled benchmark protocol (`harness.py`), experiment matrix (`scripts/bench_matrix.sh`), automated figure/table/number regeneration (`analysis/`), and six correctness tests (`tests/`).

## Headline numbers

Median step time per optimizer step on one RTX 5090 Laptop GPU, LIBERO recipe (256 px, two camera views), medians of 3 repeats. `wall-x` = the upstream trainer, as shipped.

| micro-batch | wall-x (FSDP2 + AdamW) | Megatron-Core eager | Megatron-Core + CUDA graph | speed-up |
|---:|---:|---:|---:|---:|
| 1 | 138.3 ms | 98.9 ms | 73.2 ms | 1.89× |
| 2 | 146.9 ms | 104.2 ms | 83.7 ms | 1.76× |
| 4 | 170.0 ms | 118.0 ms | 105.5 ms | **1.61×** |
| 8 | 232.6 ms | 171.7 ms | 159.0 ms | 1.46× |
| recipe: 4 × accum 4 | 500.6 ms | 323.6 ms | — | 1.55× |

torch 2.10.0, graph = `--cuda-graph manual`. Additional highlights across the study:
- **Full capture (torch 2.14.1, `--cuda-graph full`)**: the exact recipe (4 micro-batches × 4 accum) runs as **one** CUDA graph in **317.7 ms** vs. **578.9 ms** for wall-x (**1.82×**); micro-batch 4 runs in 112.9 vs. 187.5 ms (**1.66×**), micro-batch 1 in 79.9 vs. 140.0 ms (**1.75×**).
- **Compute-bound fp8 (448 px, eager static shapes, torch 2.10)**: fp8 speeds up 448 px B=4 by **1.35×** (`DelayedScaling`, 157.3 ms, **1.79×** vs. wall-x) / **1.38×** (`Float8BlockScaling`, 153.7 ms, **1.83×** vs. wall-x), and 448 px B=8 by **1.32×** (365.0 → **277.3 ms** — where wall-x OOMs on 24 GB).
- **Blackwell NVFP4 + `FullCudaGraphWrapper` (`--nvfp4 --cuda-graph full`, torch 2.14, `sm_120`)**: combining `Tp_bud % 32 == 0` static packing, `is_first_microbatch` 2D weight caching, and 4-bit stashed-activation compression cuts `T4` (`global_batch = 16`, 256 px) step time to **165.9 ms** (`B=8×2`, **96.4 samples/s**, **95.9% BF16-eq MFU**, `-3.5 GiB` VRAM vs. BF16 graph) and **161.3 ms** (`B=16×1`, **99.2 samples/s**, **98.7% BF16-eq MFU**, **1.58×–1.97×** vs. Megatron-Core BF16, **3.49×–3.59×** vs. wall-x), projecting **1.79×** pure (**107.0% BF16-eq MFU**) / **1.55×** net (with 20% BF16 cool-down) speedup on the full 36-layer `wall-oss-0.5` (**1.99×** pure / **1.66×** net at 448 px), while 3-GEMM operator kernels reach **400.9 TFLOP/s** (**4.65×** over BF16).
- **TP = 2 mechanism check (one GPU, Gloo)**: per-rank peak memory drops from 14.22 GiB to **7.56 GiB** (vs. 8.08 GiB for wall-x FSDP2 DP=2), with fp32 forward relative error ≤ **8.1e-5** against TP = 1.

Read [Scope and limitations](#scope-and-limitations) before quoting any of this. Gains shrink as the step becomes compute-bound (≈1.3× at the full 36-layer depth, extrapolated), sequence packing buys nothing on a homogeneous single-embodiment dataset (1.25% padding), and Muon costs ≈410 ms/step in both frameworks (2.4× AdamW for wall-x, 3.5× for Megatron-Core) because Newton–Schulz scales with parameter count rather than tokens. All timings come from **one GPU and a depth-truncated proxy**.

## Repository layout

```
wall_mcore/            general Megatron-Core VLA training framework (~1,900 lines)
  arguments.py           recipe YAML + Megatron-LM-named CLI flags
  initialize.py          torch.distributed + Megatron-Core parallel_state, graph RNG, Gloo _NoCoalesce adapter
  data.py                upstream LeRobot data bridge + host-sync-free THD precomputation & static packing
  model.py               WallOssMcore(MegatronModule), VisionTower(Rope2D), MoTLayer(THD padding_causal), model_provider()
  converter.py           TP-aware checkpoint loader (GQA/MHA QKV layout conversion, 128-aligned ViT MLP, vocab padding)
  training.py            get_model / get_optimizer / forward_step / loss_func / train_step / Trainer (eager, manual, full)
  train.py, bench.py     production training CLI and benchmark CLI sharing the same Trainer
  harness.py             controlled measurement protocol (Phase A/B, torch.profiler kernel filtering, 0.25 s nvidia-smi telemetry)
nvfp4/                 NVFP4 (E2M1) microscaling operators, diagnostics & VLA training ablation suite
  nvfp4_quant.py         two-level NVFP4 E2M1 quantizer (1D/2D 16x16, RTN/SR, Hadamard/RHT, 3-GEMM, pad32), spectral & grad probes
  walloss_utils.py       CRN velocity / t-bucket MSE, 10-step Euler ODE rollout & single-layer perturbation harness
  exp1..exp8_*.py        layer sensitivity, loss-gap recipes, spectral/EoRA/NTK predictors, RHT & AdamW/Muon, dead-zone SR/EF, 1.2k & 10k long-horizon runs, SM120 performance benchmarks
  run_all.py             isolated-subprocess orchestrator recording results/nvfp4/env_manifest.json
tests/                 correctness gate (tests/run_all.sh runs framework + NVFP4 unit & empirical verification suites)
scripts/               environment build, data & checkpoint preparation, experiment matrix & trace scripts
bench/                 four micro-benchmarks: GEMM calibration, padding stats, grad-accum precision, fp8 GEMM micro
analysis/              results/*.json -> paper tables/figures (make_figures.py, gen_numbers.py, trace_busy.py, plot_nvfp4.py)
configs/libero_t4.yaml upstream TrainConfig recipe for LIBERO-10 fine-tuning
results/               benchmark JSONs + logs, plus results/nvfp4/ (RTX 5090 NVFP4 empirical study logs)
requirements/          pinned package lists + environment manifests for torch 2.10 and torch 2.14
```

## Megatron-Core and TransformerEngine features used

Megatron-Core (`0.20.1`) is used as a library only (`megatron.core`, no `megatron.training`); `wall_mcore/` is laid out like `megatron.training` and calls `megatron.core` in the exact order of Megatron-LM's `training.py`. Every interface below is called directly from `wall_mcore/`.

| group | interface | used for |
|---|---|---|
| model blocks | `MegatronModule`, `TransformerConfig` | base class, and unified per-stream config (RMSNorm, SwiGLU, bf16, TP size, recompute, M-RoPE section) |
| | `TELayerNormColumnParallelLinear`, `TERowParallelLinear` | Megatron-Core's TE linear wrappers (column / row TP split): fused RMSNorm+QKV and MLP fc1; output projections and MLP fc2 |
| | `MLP`, `MLPSubmodules` | gated SwiGLU MLP built from the two linears, fused bias + activation |
| | `TEDotProductAttention` | THD varlen attention: `padding_causal` for LM joint attention, `padding` for ViT windows and full image |
| | `PackedSeqParams` | THD sequence boundaries (`cu_seqlens`, `max_seqlen`): LM, ViT window, ViT full image |
| | `TENorm` | RMSNorm: final norm of each expert, ViT `ln_q` |
| | `MultimodalRotaryEmbedding` | LM M-RoPE, section `[16, 24, 24]` (ViT uses custom `Rope2D` because upstream shares 20 freqs across h/w) |
| | `VocabParallelEmbedding`, `vocab_parallel_cross_entropy` | TP-sharded token embedding tied with the output head; cross entropy on labelled prefix tokens |
| | `init_method_normal`, `scaled_init_method_normal` | Megatron-Core initialisers (only randomly initialised parameters) |
| parallel state | `parallel_state` | `initialize_model_parallel`, TP / DP rank and world size; data loader sharded over DP ranks only |
| | `model_parallel_cuda_manual_seed` | TP RNG tracker; `use_cudagraphable_rng` for CUDA graph capture |
| | `DistributedDataParallel`, `DistributedDataParallelConfig` | contiguous fp32 `main_grad` buffer per parameter, `no_sync`, bucketed reduction (`overlap_grad_reduce` and distributed optimizer off by default) |
| | `finalize_model_grads` | gradient sync across DP ranks and tied embedding sync across TP ranks |
| | tensor parallelism (`--tensor-model-parallel-size`) | heads, KV groups, linears, and vocabulary split over TP; checkpoint sliced per rank; Muon with `muon_tp_mode="duplicated"` (checked at TP = 2 on one GPU over Gloo) |
| training loop | `get_forward_backward_func` (`forward_backward_no_pipelining`) | forward-backward schedule and `forward_step` / `loss_func` hooks |
| | `FullCudaGraphWrapper` | whole schedule in one CUDA graph, gradient accumulation included (torch ≥ 2.14, `use_single_mempool=True`) |
| | `get_megatron_optimizer`, `OptimizerConfig` | AdamW (`Float16OptimizerWithFloat16Params` + `FusedAdam`); Muon (`TensorParallelMuon`, chained with AdamW); routing by parameter tags |
| | `optimizer_cuda_graph` | capture the optimizer step in a graph too (no gain on this model) |
| | `recompute_granularity`, `recompute_modules` | full (`uniform`) and selective (`core_attn`) activation recomputation |
| TransformerEngine 2.21 | `LayerNormLinear`, `Linear`, `RMSNorm` | fused norm + GEMM, GEMM, RMSNorm (through the wrappers above) |
| | `DotProductAttention` | THD attention kernels; backend by `NVTE_BACKEND` / `--attention-backend` (FlashAttention-2 by default on the tested GPU) |
| | fused bias + SwiGLU | `bias_activation_fusion` |
| | `fp8_autocast` / `autocast` with `DelayedScaling`, `Float8BlockScaling`, `NVFP4BlockScaling` | fp8 and NVFP4 (`SR + 2D 16×16`) GEMMs for the prefix stream and ViT linears |

Not used by default: sequence parallelism (`--sequence-parallel` flag exposed, untested), pipeline / context / expert parallelism (not wired; `model_type` and `set_input_tensor` hooks are in place), the distributed optimizer (ZeRO-1), `HybridDeviceOptimizer`, Megatron-Core distributed checkpointing, and the fusion switches `masked_softmax_fusion`, `persist_layer_norm`, `gradient_accumulation_fusion`, `apply_rope_fusion` (all off). The `mlp` entry of `--recompute-modules` is accepted for CLI compatibility but has no effect on the custom `MoTLayer`/`VitBlock` modules.

## Requirements

* One CUDA GPU with ≥ 24 GB memory (or a multi-GPU node for real NCCL TP × DP runs). Everything was measured on an RTX 5090 Laptop (`sm_120`); kernels (TransformerEngine, flash-attn) are compiled for the GPU's compute capability (`CUDA_ARCH`, default `120`).
* Linux (developed in WSL2 Ubuntu), a CUDA 13 toolkit (`nvcc`; 13.3 used), a C++ compiler, [uv](https://docs.astral.sh/uv/).
* Python 3.12. Two environments were tested: **torch 2.10.0** (main environment) and **torch 2.14.1** (needed for `--cuda-graph full`, which relies on `torch.autograd.graph.set_override_stale_capture_stream`).
* Software: Megatron-Core 0.20.1, TransformerEngine 2.21.0, flash-attn 2.8.3, `emerging-optimizers` 0.3.0 (Megatron-Core's Muon backend), LeRobot v0.4.4, and the upstream wall-x checkout (read-only data pipeline + reference model).
* Data: LIBERO-10 in LeRobot format (0.6 GB) and the released wall-oss-0.5 checkpoint (8.3 GB; the three truncated variants take 3.5 GB).
* Disk and time: about 8 GB per environment. `scripts/build_env.sh` took ~7 minutes for torch 2.10 and ~14 minutes for torch 2.14 (which compiles flash-attn from source).

## Setup

All scripts run from the repository root. `scripts/env.sh` holds the environment variables (`VENV`, default `~/venvs/wallmcore`; `~/venvs/wallmcore214` for torch 2.14; `WALLX_ROOT` for the upstream checkout). Source it before running plain `python` / `torchrun` commands:

```bash
source scripts/env.sh                        # torch 2.10 environment
# export VENV=~/venvs/wallmcore214; source scripts/env.sh    # torch 2.14 environment (--cuda-graph full)
```

### 1. Clone this repository

```bash
git clone https://github.com/zhaosiying12138/wall-x-love-megatron-core.git
cd wall-x-love-megatron-core
```

### 2. Upstream checkout

The data pipeline (dataset, processors, collator), the flow-matching head, and the reference model for parity tests come from the upstream project, imported read-only through `PYTHONPATH`:

```bash
git clone https://github.com/X-Square-Robot/wall-x.git ~/codebase/wall-x
git -C ~/codebase/wall-x checkout 7b0ca33          # the commit the study was measured with
```

### 3. Build the environment

```bash
bash scripts/build_env.sh                # torch 2.10.0 -> ~/venvs/wallmcore
bash scripts/build_env.sh 2.14.1         # torch 2.14.1 -> ~/venvs/wallmcore214 (--cuda-graph full), optional
```

The script creates the venv with `uv`, installs the pinned wheels of `requirements/torch-2.10.txt` (or `torch-2.14.txt`), compiles TransformerEngine's torch binding (and flash-attn for torch 2.14), and installs Megatron-Core, the Muon backend, LeRobot v0.4.4 (`vendor/lerobot`), and this package. `requirements/*.manifest.txt` hold the complete environment manifests.

### 4. Data

```bash
HF_ENDPOINT=https://hf-mirror.com bash scripts/prepare_data.sh     # HF_ENDPOINT is optional
```

Downloads `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot` (LIBERO-10, LeRobot v2.1), converts it to LeRobot v3.0 (using a temporary PyAV 19 overlay for the conversion command only), and computes normalization statistics. Result: `data/libero_10_no_noops` and `data/libero_10_no_noops_norm_stats.json`.

### 5. Checkpoint

```bash
huggingface-cli download x-square-robot/wall-oss-0.5 --local-dir ~/weights/wall-oss-0.5
python scripts/prepare_checkpoint.py --src ~/weights/wall-oss-0.5 --variant all     # T4, T2, T1 -> weights/
```

`prepare_checkpoint.py` slices the released checkpoint by depth (widths untouched) in the upstream layout and adds a seeded `propri_proj` matrix that the release does not ship. The slice is lossless and composes (T4 → T1 reproduces release → T1 bit for bit). `weights/wall-oss-0.5-T4` is the default model; `--ckpt weights/wall-oss-0.5-T1` / `-T2` select the shallower depth variants.

### 6. Run the tests

```bash
bash tests/run_all.sh            # everything the selected torch supports
bash tests/run_all.sh quick      # data unit tests + kernel sanity only (no model, ~1 minute)
```

## Training and scaling to multi-GPU clusters

```bash
# Single GPU, eager, LIBERO recipe (micro-batch 4 x accum 4 = global batch 16)
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 \
    --out runs/libero_t4.json --save runs/libero_t4.pt
```

One optimizer step per iteration follows Megatron-LM's exact `train_step` order: `ddp.zero_grad_buffer()` + `optimizer.zero_grad()` → Megatron-Core forward-backward schedule over all micro-batches → `finalize_model_grads` → `optimizer.step()` → cosine LR schedule. `--save` writes weights in this port's parameter layout (no export back to the upstream layout; no resume option).

Common single-GPU, emulated multi-rank, and real multi-GPU launches:

```bash
# Full-iteration CUDA graph (4 micro-batches + gradient accumulation in ONE graph; torch >= 2.14)
export VENV=~/venvs/wallmcore214; source scripts/env.sh
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train --cuda-graph full \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4_full.json

# High-resolution FP8 training (448 px, TransformerEngine DelayedScaling or Float8BlockScaling)
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train --resolution 448 --fp8 --fp8-recipe block \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4_fp8.json

# High-throughput NVFP4 + Full-iteration CUDA graph (SM120 NVFP4BlockScaling SR+2D + weight caching; torch >= 2.14)
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train --nvfp4 --cuda-graph full \
    --train-iters 400 --micro-batch-size 8 --global-batch-size 16 --out runs/libero_t4_nvfp4_full.json

# Native Megatron-Core Muon on 2-D matrices + AdamW on the rest
torchrun --standalone --nproc_per_node=1 -m wall_mcore.train --optimizer muon \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4_muon.json

# Single-GPU two-rank TP=2 mechanism emulation (Gloo + shared GPU; no timing claim)
torchrun --standalone --nproc_per_node=2 -m wall_mcore.train --tensor-model-parallel-size 2 \
    --distributed-backend gloo --shared-gpu --train-iters 10 --micro-batch-size 4 --global-batch-size 4

# Real multi-GPU cluster (drop --shared-gpu and gloo -> defaults to NCCL, zero code changes)
# e.g. 2 GPUs with TP=2, or 8 GPUs with TP=2 x DP=4 (global_batch = micro x accum x DP)
torchrun --standalone --nproc_per_node=2 -m wall_mcore.train --tensor-model-parallel-size 2 \
    --train-iters 400 --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4_tp2.json
```

When scaling up on real multi-GPU / multi-node hardware, the same Megatron-Core substrate lets you flip on `overlap_grad_reduce=True` and `use_distributed_optimizer=True` (ZeRO-1) in `make_ddp()` / `get_optimizer()`, use Muon past its ~6.8k tokens/step break-even point, and extend along SP (`--sequence-parallel`), CP, and PP (`set_input_tensor` already wired).

### Flags

Model, data, and optimizer hyper-parameters come from the recipe (`--config`, upstream `TrainConfig` schema); flags override or extend it using Megatron-LM's names.

| flag | default | meaning |
|---|---|---|
| `--config PATH` | `configs/libero_t4.yaml` | recipe |
| `--ckpt DIR` | `weights/wall-oss-0.5-T4` | depth-truncated checkpoint; model depth is read from `truncation_meta.json` |
| `--micro-batch-size N` | recipe (4) | samples per forward pass |
| `--global-batch-size N` | recipe (16) | samples per optimizer step = micro-batch × micro-batches × data-parallel size |
| `--train-iters N` | 1000 | optimizer steps (`train` only) |
| `--lr`, `--weight-decay`, `--clip-grad` | recipe | optimizer hyper-parameters |
| `--optimizer {adam,muon}` | `adam` | AdamW everywhere, or Muon on 2-D matrices + AdamW elsewhere |
| `--muon-lr` | 0.004 | Muon lr (Megatron-Core scales a step by `lr · √max(m, n)`, so 0.004 = upstream 0.02 × 0.2) |
| `--tensor-model-parallel-size N` | 1 | tensor parallelism (`N <= num_key_value_heads`) |
| `--sequence-parallel` | off | sequence parallelism together with TP (flag only; untested) |
| `--recompute-granularity {selective,full}` | off | activation recomputation; with `selective`, `--recompute-modules core_attn,mlp` (`core_attn` active) |
| `--attention-backend {auto,flash,fused,unfused}` | `auto` | TransformerEngine attention backend |
| `--bf16-grads` | off | bf16 gradient buffers instead of fp32 |
| `--fp8`, `--fp8-recipe {delayed,block}` | off, `delayed` | fp8 GEMMs for the prefix stream and ViT linears (eager, static shapes) |
| `--nvfp4` | off | Blackwell NVFP4 (`NVFP4BlockScaling`: SR + 2D `16×16` weights, `Tp_bud % 32 == 0` static shapes + multi-microbatch weight caching; compatible with `--cuda-graph manual/full`) |
| `--cuda-graph {manual,full}` | eager | `full`: `FullCudaGraphWrapper` around the whole forward-backward (torch ≥ 2.14); `manual`: `torch.cuda.graph` around one micro-batch (torch 2.10) |
| `--optimizer-cuda-graph` | off | capture the optimizer step in a graph too |
| `--static-shapes`, `--token-budget N` | off, probed | pad every batch to a fixed token budget (needed by CUDA graphs and fp8) |
| `--distributed-backend {auto,nccl,gloo}`, `--shared-gpu` | `auto` | `gloo` + `--shared-gpu`: multiple ranks on ONE GPU (TP/DP emulation) |
| `--seed N` | 1234 | seed of the model-parallel RNG tracker and of the data order (offset by DP rank only) |
| `--resolution`, `--action-horizon`, `--num-workers` | recipe | data overrides |
| `--stretch-prompt 1,2` | off | mixed-length prompt emulation: every 2nd sample gets a 2× prompt (throughput only) |

## Tests

`tests/run_all.sh` runs them in order; each prints `[PASS]`/`[FAIL]` lines with thresholds and exits non-zero on failure. Logs go to `logs/tests/`.

| script | verifies |
|---|---|
| `test_data.py` | CPU, against upstream: M-RoPE position ids and ViT window index / 2-D positions are element-wise equal; packed batches are a bijection of valid tokens; static-shape batches keep fixed shapes; `stretch_batch` only inserts text |
| `smoke_env.py` | kernels: TransformerEngine fused layers and attention (all 4 backends) and flash-attn varlen kernel against fp32 references |
| `smoke_model.py` | end-to-end: checkpoint fully loaded (110 tensors, 783,891,712 parameters), AdamW and Muon steps update parameters with finite loss / grad norm, LR schedule runs (eager and CUDA graph), Muon routes matrices to Muon and the rest to AdamW |
| `parity.py` | port vs. upstream model on real LIBERO batches: image embeddings, hidden states, flow loss, and gradients. fp32: rel err ≤ 2e-3 (hidden), grad cosine ≥ 0.99999; bf16: ≤ 2e-2, ≥ 0.9995 |
| `graph_check.py` | both CUDA-graph modes against eager with the same flow-matching noise: flow loss and every parameter's fp32 `main_grad` (cosine ≥ 0.9999; measured 0.999998 manual / 1.000000 full) |
| `tp_check.py` | TP = 1 vs. TP = 2 on one GPU (Gloo): fp32 rel err ≤ 1e-3 (measured ≤ 8.1e-5), bf16 ≤ 2e-2 |
| `test_nvfp4_quant.py` | NVFP4 E2M1 codebook & `a/24` subnormal dead zone, 1D vs. 2D `16×16` forward/backward weight symmetry, orthonormal Sylvester Hadamard / RHT round-trip, unbiased SR `1/K` variance decay, scale-invariant kurtosis, Eckart–Young `rho_k`, Muon `NS5` FP64 equivariance (`< 1e-13`), `pack_batch_pad32`, and SM120 TE `NVFP4BlockScaling` parity |
| `test_nvfp4_study.py` | End-to-end verification of `results/nvfp4/*.json` (`env_manifest`, `exp1`–`exp6`), strict finiteness, controlled 1,200-step data-order SHA256 checksums, R2 refinement gates, `analysis/plot_nvfp4.py` AST purity, and 13-figure PNG generation |

## Benchmarks and the paper's numbers

```bash
bash scripts/bench.sh my_tag --micro-batch-size 4 --global-batch-size 4     # one run -> results/my_tag.json
bash scripts/bench_matrix.sh E1 E2 E3 E4 E5 E7 E8F                           # full matrix, torch 2.10
VENV=~/venvs/wallmcore214 TAGSUF=_t214 bash scripts/bench_matrix.sh E1 E1F E5F   # torch 2.14 + full CUDA graph
bash scripts/bench_traces.sh                                                # profiler traces for GPU-busy analysis
python bench/calib.py && python bench/pad_stats.py && python bench/grad_accum_precision.py && python bench/fp8_micro.py
python analysis/gen_numbers.py && python analysis/make_figures.py && python analysis/trace_busy.py
```

The measurement protocol (`wall_mcore/harness.py`): warm-up → Phase A (per-step wall time, synchronised each optimizer step) → Phase B (back-to-back steps with one final sync) → `torch.profiler` over 2–4 steps (user annotations filtered by `self_device_time_total > 0`) → peak memory → 0.25 s `nvidia-smi` telemetry throughout. `results/` holds all 275 result JSONs (including `invalid/`, `pitfall/`, `recheck/`, and `e1_busy.json`) so `analysis/` regenerates every table, figure, and number without re-running anything.

**GPU state matters when re-measuring.** Paper numbers come from back-to-back runs under sustained load. Re-measuring after idle/sleep on a laptop GPU showed two DVFS effects: for the first minutes 256 px configs were ≈13% slower, and the manual-graph step time is bimodal (≈105 ms at 14 GHz memory clock vs. ≈116 ms at 11 GHz), while compute-bound points (448 px, B=8, fp8) were unaffected. Sample `nvidia-smi --query-gpu=clocks.mem,utilization.gpu -lms 200` and compare `bench.profile.kernel_launches_per_step` first.

| experiment | what it varies | result tags |
|---|---|---|
| `E1` | micro-batch 1/2/4/8, eager vs. manual CUDA graph, 4 × 4 recipe | `mce_B*`, `mcg_B*`, `mce_B4a4` |
| `E2` | visual tokens: 448 px and 336 px, recomputation variants | `mce_{448,336}_B*`, `mcg_*`, `mce_448_B4_{sel,full}` |
| `E1F` | `--cuda-graph full` (torch 2.14), `+ --optimizer-cuda-graph` | `mcf_B*`, `mcf_B4a4`, `mfo_B4` |
| `E3` | mixed-length prompts (every 2nd sample 2× / 4×) | `mce_mix*x`, `mcg_mix*x` |
| `E4` | Muon instead of AdamW | `mc_muon_r*`, `mc_muon_tr` |
| `E5` / `E5F` | training parity: 400 steps × 3 seeds at the exact recipe | `mce_tr_s*`, `mc_muon_tr`, `mcf_tr_s*_t214` |
| `E7` | depth T1 / T2 / T4 | `mce_T*`, `mcg_T*` |
| `E8F` | fp8 GEMMs, 256 px and 448 px | `mce_B4s`, `mcf8_*`, `mcb8_*`, `mce_*_B*s` |

## NVFP4 low-precision VLA training diagnostics (`nvfp4/`)

`nvfp4/` extends `wall_mcore` with a hardware-calibrated **NVFP4 (E2M1, `G=16`, FP8 E4M3 block scale + FP32 global scale)** microscaling operator library and six controlled experiments on Blackwell **RTX 5090 (`sm_120`, TransformerEngine 2.21.0 `NVFP4BlockScaling`)**, studying why naive 4-bit training degrades heterogeneous VLA flow-matching policies and how to close the loss and trajectory gap against BF16:

```bash
# Run the NVFP4 operator unit tests + empirical verification & figure-generation checks (~15 s)
python tests/test_nvfp4_quant.py && python tests/test_nvfp4_study.py

# Regenerate all 16 diagnostic, 10k-horizon & performance figures from results/nvfp4/*.json -> paper/nvfp4/
python analysis/plot_nvfp4.py --out paper/nvfp4

# Re-run the full GPU experiment suite (exp1..exp5, plus optional exp6 1.2k-step, exp7 10k-step & exp8 performance)
python -m nvfp4.run_all --include-exp6
```

| module | scope and key empirical checks (`results/nvfp4/`) |
|---|---|
| `nvfp4_quant.py` & `walloss_utils.py` | Two-level E2M1 1D & 2D (`16×16`) quantizers calibrated against TE `NVFP4BlockScaling` (`x_dequant_exact_frac = 1.0`), `1/√d` Sylvester Hadamard & block RHT, 3-GEMM `NVFP4SimulatedLinear`, THD `pack_batch_pad32` (`M % 32 == 0` for SM120 TE `wgrad_gemm`), Common Random Numbers (CRN) `t`-bucket velocity MSE, and 10-step Euler ODE rollout evaluation |
| `exp1_layer_sensitivity.py` | Single-layer W4A4G4 / W4A16 & native SM120 TE sensitivity probing across all **57** `wall-oss-0.5-T4` modules (32 admissible layers across ViT blocks and LM prefix linears; action expert, `vit_stem`/`vit_merger`, `embed`, and `ActionProcessor` kept in high precision) |
| `exp2_loss_gap_recipes.py` | Progressive mixed-precision recipe ablations on `WallOssMcore` (LIBERO-10) and a controlled dual-head Cross-Entropy vs. Flow-Matching model isolating high-`t` (`t ≥ 0.75`) velocity MSE and ODE rollout divergence |
| `exp3_spectral_correlation.py` | Pre-quantization spectral/norm predictors (`kappa`, `stable_rank`, `e_2`, activation-weighted `e_act`, bilateral energy) vs. empirical layer sensitivity, 12 synthetic stress-test matrices (`W1` vs. `W2` E2M1 grid blindness), closed-form EoRA rank-`k` residual `rho_k`, and empirical NTK distillability |
| `exp4_rotation_adamw_vs_muon.py` | 20-way in-GEMM RHT placement × cadence × group-size (`G=16` vs. `G=64`) ablation, persistent rotation (`W' = U W V^T`) equivariance under SGD / Muon (`NS5` FP64 relative error `2.90e-15`) vs. AdamW basis sensitivity and weak-singular noise amplification, plus spherical-normalization autograd Jacobians (`symmetric stopgrad(r)`) |
| `exp5_gradient_zeroing_outliers.py` | Real `WallOssMcore` heavy-tailed gradient telemetry (`a/24` subnormal dead-zone zeroing `p_newzero`, raw gradient cosine illusion vs. stateful AdamW/Muon update cosine collapse), `40:1` vs. `1000:1` rotated-code trap, `1/K` unbiased SR variance decay (slope `-1.005`), and Error Feedback |
| `exp6_long_horizon_training.py` | **1,200-step** controlled training across 6 `WallOssMcore` LIBERO-10 recipes and 6 dual-head CE+Flow recipes (identical data-order SHA256 checksums), out-of-timer tensor kurtosis/SQNR/dead-zone probes, and closed-loop late-stage diagnostics with BF16 cool-down / MS-EDEN scale refinement |
| `exp7_10k_long_horizon.py` | **10,000-step** (`160,000` LIBERO-10 robot trajectories on 783.9M `WallOssMcore` + `320,000` infinite-stream samples across 8 factorial dual-head CE+Flow recipes) ultra-long-horizon validation, diagnosing sub-grid Voronoi drift (`10.9%–12.1%`), step-8,001 switch shock, single-cosine tail integrated-LR starvation (`4.69%`), and Round-3 (`R3`) Zero-Shock Grid Snap / Master Preservation + Momentum Flush + Re-warmed Relaxation Bridge + Polyak-Ruppert Tail EMA |
| `exp8_nvfp4_performance_vs_bf16.py` | Four-level **RTX 5090 (`sm_120`) NVFP4 performance & MFU benchmark** vs. BF16 and FP8: 3-GEMM rooflines (**400.9 TFLOP/s**, **4.65×**), mixed-precision layer-pair CUDA Graph launch-bubble elimination (**1.68×–2.06×**), end-to-end `WallOssMcore` throughput (**96.4–99.2 samples/s**, **6.03–6.20 steps/s**, **95.9%–98.7% BF16-eq MFU**, `-3.5` to `-3.8 GiB` VRAM), and `T1/T2/T4 → 36-layer (4.16B)` scaling (**1.79×–1.99×** pure / **1.55×–1.66×** net with 20% cool-down) |

## The baseline measurements

The `wall-x` numbers (tags `wx_*` in `results/`, and `results/logs/wallx_smoke_adamw.log`) were measured with the upstream wall-x trainer as shipped (commit `7b0ca33`) on the same truncated checkpoint and recipe. The original result files and logs are kept unchanged and read directly by `analysis/`.

## Troubleshooting

* **`import torch` fails with `undefined symbol: ncclCommResume`** (torch 2.14 environment). `nvidia-nccl-cu12` and `nvidia-nccl-cu13` both install `libnccl.so.2`; torch 2.14 needs `cu13`. `scripts/build_env.sh` reinstalls `nvidia-nccl-cu13==2.30.7` last — keep that order.
* **`import flash_attn` fails with `libcudart.so.12` not found.** A CUDA 12 wheel came out of uv cache. For torch 2.10 install the GitHub release wheel for CUDA 13 + C++11 ABI with `--no-cache`; for torch 2.14 compile from source with `-std=c++20` (`build_env.sh` handles both).
* **TransformerEngine's torch binding: "Remote end closed connection" or `undefined symbol`.** The sdist tries to download a torch 2.9 wheel. Build locally with `NVTE_PYTORCH_FORCE_BUILD=TRUE` and `uv pip install --no-cache --reinstall --no-build-isolation`.
* **`CUDA driver error: device not ready` or `Failed to create GPU mapping` on WSL2.** This is how GPU OOM manifests on WSL2 (or a reference cycle holding ~7 GiB after `del trainer` — call `gc.collect(); torch.cuda.empty_cache()`).
* **Step times ~13% slower than reported.** Check laptop `clocks.mem` (14 vs. 11 GHz) and `kernel_launches_per_step` (see *GPU state matters when re-measuring*).
* **`invalid usage` from NCCL with two ranks on one GPU.** NCCL refuses two ranks on one device; same-GPU emulation requires `--distributed-backend gloo --shared-gpu`.

## Scope and limitations

* **One GPU measured.** No multi-GPU speed-up claim is made anywhere. Tensor parallelism is verified numerically and by memory sharding (two ranks emulated on one GPU over Gloo); sequence parallelism is exposed as a flag but untested; real multi-GPU DP/TP scaling, pipeline parallelism, and context parallelism remain for multi-GPU hardware.
* **Depth-truncated proxy.** 0.79B trainable parameters instead of 4.16B. Per-layer costs are measured and linearly extrapolated to 36 layers (≈1.3×); real-depth activation memory will shift recomputation trade-offs.
* **One dataset, one recipe.** LIBERO-10 fine-tuning at 256 px (plus 336/448 px and symmetric mixed-length prompt sweeps). No policy-level rollout evaluation (success rates): training parity is judged on flow loss.
* Saved checkpoints use this port's parameter layout only; there is no converter back to the upstream checkpoint format.

## Acknowledgments and citations

This project builds on the released work of others:

* **wall-oss-0.5 and wall-x** (X Square Robot) — the model, training code, and data pipeline this repository builds on (Apache-2.0).
* **LIBERO** — *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning* (Bo Liu et al., 2023), and `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`.
* **Megatron-Core / Megatron-LM** (NVIDIA), **TransformerEngine**, and **Megatron Emerging Optimizers** (Muon).
* **LeRobot** (Hugging Face), **flash-attn** (Tri Dao), **Qwen2.5-VL**, and **PyTorch**.

Third-party licenses: [THIRD_PARTY.md](THIRD_PARTY.md).

If you use this repository in academic work, cite it as:

```bibtex
@software{wall_x_love_mcore,
  author  = {{wall-x-love-mcore contributors}},
  title   = {wall-x-love-mcore: a general Megatron-Core VLA training framework implemented on wall-oss-0.5},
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
