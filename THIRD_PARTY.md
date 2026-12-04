# Third-party components

wall-x-love-mcore is licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)). It builds on the components
below; they keep their own licenses and are not re-licensed here. "Version" is what the paper was measured
with (`requirements/*.manifest.txt` has the complete package manifests).

## Software

| Component | Version | License | Used for |
|---|---|---|---|
| [wall-x](https://github.com/X-Square-Robot/wall-x) — training code for wall-oss | commit `7b0ca33` | Apache-2.0 | imported read-only through `PYTHONPATH` (`WALLX_ROOT`): the LeRobot dataset wrapper, processors and collator of the data pipeline, the flow-matching head, and the reference model of the parity tests |
| [Megatron-Core](https://github.com/NVIDIA/Megatron-LM) | 0.20.1 | Apache-2.0 | the training substrate: parallel state, blocks, `DistributedDataParallel`, schedules, optimizer |
| [TransformerEngine](https://github.com/NVIDIA/TransformerEngine) | 2.21.0 | Apache-2.0 | fused layers, attention kernels, fp8 GEMMs, the fused AdamW |
| [Megatron Emerging Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers) | 0.3.0 | Apache-2.0 | Megatron-Core's Muon backend |
| [flash-attn](https://github.com/Dao-AILab/flash-attention) | 2.8.3 | BSD-3-Clause | varlen attention (`tests/smoke_env.py`, optional attention backend) |
| [LeRobot](https://github.com/huggingface/lerobot) | v0.4.4 | Apache-2.0 | dataset format, the v2.1 → v3.0 converter and the normalization-statistics script of `scripts/prepare_data.sh` (cloned to `vendor/lerobot`, not committed) |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.10.0 / 2.14.1 | BSD-3-Clause | — |
| [Transformers](https://github.com/huggingface/transformers) | 5.2.0 | Apache-2.0 | Qwen2.5-VL reference code (ViT window index, rotary positions) used by the data unit tests |
| [NumPy](https://numpy.org), [PyYAML](https://pyyaml.org), [PyAV](https://github.com/PyAV-Org/PyAV), [safetensors](https://github.com/huggingface/safetensors), [accelerate](https://github.com/huggingface/accelerate), [einops](https://github.com/arogozhnikov/einops) and the other packages of `requirements/` | see manifests | BSD-3-Clause / MIT / BSD / Apache-2.0 / Apache-2.0 / MIT | — |

## Models and data

| Resource | License | Used for |
|---|---|---|
| [wall-oss-0.5](https://huggingface.co/x-square-robot/wall-oss-0.5) (X Square Robot) — the vision-language-action model whose training is ported here | the model card states no license (as of 2026-12-03); check the model page before any use beyond research | `scripts/prepare_checkpoint.py` slices it by depth into the proxy checkpoints; the weights are **not** redistributed with this repository |
| [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) | Apache-2.0 | the vision-language backbone family wall-oss-0.5 is built on (no Qwen weights are used directly) |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) — *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning* (Bo Liu et al., 2023) | code MIT; datasets CC BY 4.0 (per the LIBERO project) | the fine-tuning benchmark; used through the LeRobot-format release [`IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot), whose own card carries no license metadata; downloaded by `scripts/prepare_data.sh`, not redistributed |

The paper's `results/` directory contains measurement records (JSON) and log excerpts of the upstream wall-x
trainer and of the benchmark runs; they contain no third-party source code or model weights.
