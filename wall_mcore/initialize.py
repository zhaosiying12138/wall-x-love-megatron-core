"""Process group and Megatron-Core parallel-state initialisation: the part of `megatron.training.initialize`
this port needs, with Megatron-Core used purely as a library.
"""
from __future__ import annotations

import os

import torch

from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def init_process_group(backend: str = "auto") -> None:
    """torch.distributed only.  `auto` = NCCL on a GPU, gloo without one.  `gloo` is for the same-GPU
    multi-process emulation: NCCL rejects two ranks on one CUDA device (ncclInvalidUsage)."""
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    # the upstream data loader reads these unconditionally (torchrun normally sets them)
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("LOCAL_WORLD_SIZE", str(world))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29571")
    if backend == "auto":
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world)


class _NoCoalesce:
    """Stand-in for torch.distributed._coalescing_manager: gloo cannot coalesce all-reduces of CUDA tensors
    (ProcessGroupGloo::allreduce_coalesced: unsupported device type cuda), so the per-bucket all-reduces
    that Megatron-Core's DDP issues inside the context are sent one by one (same math, slower)."""
    def __init__(self, group=None, async_ops=False):
        self.group, self.async_ops = group, async_ops

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wait(self):
        if self.async_ops:
            torch.distributed.barrier(group=self.group)


def initialize_distributed(seed: int = 1234, tensor_model_parallel_size: int = 1, shared_gpu: bool = False,
                           cudagraph_rng: bool = False, backend: str = "auto") -> int:
    """torch.distributed + Megatron-Core model-parallel state.  Returns the global rank.

    shared_gpu   every rank uses cuda:0 (tensor-parallel emulation on one GPU; pass backend='gloo').
    cudagraph_rng  the graph-capture-safe RNG tracker, required by FullCudaGraphWrapper and torch.cuda.graph.
    """
    if shared_gpu:               # the upstream loader passes LOCAL_RANK as a barrier device id
        os.environ["LOCAL_RANK"] = "0"
    if backend == "gloo":
        import megatron.core.distributed.param_and_grad_buffer as _pb
        _pb._coalescing_manager = _NoCoalesce
    if parallel_state.model_parallel_is_initialized():      # e.g. the data bundle initialised it already
        model_parallel_cuda_manual_seed(seed, use_cudagraphable_rng=cudagraph_rng, force_reset_rng=True)
        torch.manual_seed(seed + parallel_state.get_data_parallel_rank())
        return parallel_state.get_tensor_model_parallel_rank()
    init_process_group(backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(0 if shared_gpu else int(os.environ.get("LOCAL_RANK", 0)))
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tensor_model_parallel_size,
                                             pipeline_model_parallel_size=1)
    if torch.cuda.is_available():
        model_parallel_cuda_manual_seed(seed, use_cudagraphable_rng=cudagraph_rng)
    # the data order must be identical on all TP ranks: seed by the data-parallel rank only
    torch.manual_seed(seed + parallel_state.get_data_parallel_rank())
    return int(os.environ.get("RANK", "0"))
