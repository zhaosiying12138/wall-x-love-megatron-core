"""Command-line arguments of `python -m wall_mcore.train` and `python -m wall_mcore.bench`.

A flag carries Megatron-LM's name wherever the setting exists in its pretraining scripts
(--tensor-model-parallel-size, --micro-batch-size, --global-batch-size, --lr, --train-iters,
--recompute-granularity, --recompute-modules, ...).  The model, the data and the optimizer hyper-parameters
come from the recipe YAML (--config, upstream wall-x TrainConfig schema); the flags only override or add to it.
"""
from __future__ import annotations

import argparse
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "libero_t4.yaml")
DEFAULT_CKPT = os.path.join(REPO_ROOT, "weights", "wall-oss-0.5-T4")


def resolve_path(path):
    """A path that does not exist relative to the current directory is taken relative to the repository root,
    so `--config configs/libero_t4.yaml` works from anywhere."""
    if path is None or os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(REPO_ROOT, path)


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = ap.add_argument_group("recipe")
    g.add_argument("--config", default=DEFAULT_CONFIG, help="recipe YAML (upstream TrainConfig schema)")
    g.add_argument("--ckpt", default=None,
                   help="depth-truncated checkpoint directory; the model depth is read from it (default: weights/wall-oss-0.5-T4)")
    g.add_argument("--micro-batch-size", type=int, default=None, help="samples per forward pass (default: recipe)")
    g.add_argument("--global-batch-size", type=int, default=None,
                   help="samples per optimizer step = micro-batch-size x micro-batches x data-parallel size "
                        "(default: recipe's gradient_accumulation_steps)")
    g.add_argument("--num-workers", type=int, default=None, help="data-loader worker processes (default: recipe)")
    g.add_argument("--resolution", type=int, default=None, help="override data.resolution for every camera")
    g.add_argument("--action-horizon", type=int, default=None, help="override task.action_horizon")
    g.add_argument("--seed", type=int, default=1234, help="seed of the model-parallel RNG tracker and of the data order")

    g = ap.add_argument_group("Megatron-Core")
    g.add_argument("--tensor-model-parallel-size", type=int, default=1)
    g.add_argument("--sequence-parallel", action="store_true")
    g.add_argument("--recompute-granularity", default=None, choices=[None, "selective", "full"],
                   help="activation recomputation (Megatron-LM names)")
    g.add_argument("--recompute-modules", default="core_attn,mlp",
                   help="comma list used with --recompute-granularity selective (only core_attn takes effect in this "
                        "port: its layers are custom modules, so Megatron-Core's mlp recompute does not apply)")
    g.add_argument("--attention-backend", default="auto", choices=["auto", "flash", "fused", "unfused"])
    g.add_argument("--bf16-grads", action="store_true", help="bf16 gradient buffers instead of fp32 (the upstream default)")
    g.add_argument("--fp8", action="store_true",
                   help="TransformerEngine fp8 GEMMs for the prefix stream and the ViT linears (needs static shapes)")
    g.add_argument("--fp8-recipe", default="delayed", choices=["delayed", "block"])
    g.add_argument("--nvfp4", action="store_true",
                   help="TransformerEngine NVFP4BlockScaling (SR + 2D 16x16 weights, pad32 static shapes) "
                        "for the prefix stream and ViT linears; compatible with --cuda-graph manual/full")
    g.add_argument("--hif4", action="store_true",
                   help="SM120 HiFloat4 (HiF4) native PTX Tensor Core training (coarse-grained recipe via hif4_ops)")
    g.add_argument("--hif4-recipe", default="all_mot_vit",
                   choices=["all_mot_vit", "all_linear", "prefix_vit", "attn", "grad_bf16",
                            "rht_wgrad", "rht_all", "sr_grad", "sr_all", "delayed_s10", "delayed_s4_m125",
                            "hif4_all_attn_hif8", "hif4_rht_all_attn_hif8",
                            "hif4_prefix_vit_hif8_action", "hif4_prefix_vit_hif8_action_attn"],
                   help="coarse-grained HiFloat4 recipe preset when --hif4 is enabled (default: all_mot_vit)")

    g = ap.add_argument_group("execution")
    g.add_argument("--cuda-graph", default=None, choices=[None, "manual", "full"],
                   help="full: Megatron-Core FullCudaGraphWrapper around the whole forward-backward (torch >= 2.14); "
                        "manual: torch.cuda.graph around one micro-batch (torch 2.10)")
    g.add_argument("--graph-warmup", type=int, default=3, help="eager iterations before the graph is captured (--cuda-graph full)")
    g.add_argument("--optimizer-cuda-graph", action="store_true", help="capture the optimizer step in a CUDA graph as well")
    g.add_argument("--static-shapes", action="store_true", help="pad every batch to a fixed token budget (needed by CUDA graphs and fp8)")
    g.add_argument("--token-budget", type=int, default=None, help="packed sequence length of a static-shape batch (default: probe the loader)")

    g = ap.add_argument_group("optimizer")
    g.add_argument("--optimizer", default="adam", choices=["adam", "muon"])
    g.add_argument("--lr", type=float, default=None, help="default: recipe")
    g.add_argument("--weight-decay", type=float, default=None, help="default: recipe")
    g.add_argument("--clip-grad", type=float, default=None, help="default: recipe")
    g.add_argument("--muon-lr", type=float, default=0.004,
                   help="Muon lr for --optimizer muon (Megatron-Core scales a step by lr * sqrt(max(m, n)); 0.004 = the "
                        "upstream baseline's 0.02 x its 0.2 update-scale factor)")
    g.add_argument("--muon-weight-decay", type=float, default=0.0)
    g.add_argument("--adamw-lr", type=float, default=1e-3, help="lr of the AdamW-managed groups under --optimizer muon")
    g.add_argument("--adamw-weight-decay", type=float, default=0.01)

    g = ap.add_argument_group("distributed")
    g.add_argument("--distributed-backend", default="auto", choices=["auto", "nccl", "gloo"],
                   help="gloo: tensor-parallel emulation with several ranks on ONE GPU (NCCL refuses that)")
    g.add_argument("--shared-gpu", action="store_true", help="every rank uses cuda:0 (the same-GPU emulation)")

    g = ap.add_argument_group("scenario")
    g.add_argument("--stretch-prompt", default=None,
                   help="mixed-length prompt emulation: '1,2' = every 2nd sample gets a 2x prompt (throughput only)")
    return ap


def add_train_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    add_common_args(ap)
    g = ap.add_argument_group("training")
    g.add_argument("--train-iters", type=int, default=1000)
    g.add_argument("--log-interval", type=int, default=1)
    g.add_argument("--save", default=None,
                   help="save the trained weights in this port's parameter layout to this file at the end (rank 0)")
    g.add_argument("--out", default=None, help="write the per-iteration loss / step time to this JSON file (rank 0)")
    return ap


def add_bench_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    add_common_args(ap)
    g = ap.add_argument_group("benchmark")
    g.add_argument("--tag", required=True, help="name of the result file: results/<tag>.json")
    g.add_argument("--warmup", type=int, default=10, help="warm-up steps")
    g.add_argument("--steps", type=int, default=40, help="timed steps per phase")
    g.add_argument("--prof-steps", type=int, default=3, help="steps recorded by torch.profiler")
    g.add_argument("--trace", default=None, help="export the torch.profiler chrome trace to this file")
    g.add_argument("--no-metrics", action="store_true", help="do not read the loss back to the host after each step")
    g.add_argument("--train-steps", type=int, default=0,
                   help="> 0: also run a loss-vs-wall-clock training run of this many steps (recorded as 'train')")
    g.add_argument("--out", default=None, help="result JSON (default results/<tag>.json)")
    return ap


def parse_args(ap: argparse.ArgumentParser, args=None) -> argparse.Namespace:
    a = ap.parse_args(args)
    a.config = resolve_path(a.config)
    a.ckpt = resolve_path(a.ckpt) or DEFAULT_CKPT
    return a
