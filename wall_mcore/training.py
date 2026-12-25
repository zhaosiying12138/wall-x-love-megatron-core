"""Training loop, laid out like `megatron.training.training` in Megatron-LM:

    model_provider()               (model.py) the MegatronModule for this configuration
    get_model()                    model -> GPU -> load checkpoint
    get_optimizer()                Megatron optimizer: AdamW everywhere, or Muon on the matrices + AdamW elsewhere
    forward_step() / loss_func()   the two hooks Megatron-Core's forward-backward schedule calls per micro-batch
    train_step()                   one optimizer step: zero grads -> forward_backward_func -> finalize grads -> step
    Trainer                        owns all of the above for one process, plus the data loader and graph state

Even the eager path runs Megatron-Core's own schedule (forward_backward_no_pipelining); the two CUDA-graph
modes only change how that schedule is executed:

    --cuda-graph full     captured by Megatron-Core's FullCudaGraphWrapper (torch >= 2.14); gradient
                          accumulation stays inside the graph
    --cuda-graph manual   torch.cuda.graph around [forward -> autograd.grad -> main_grad.copy_] for torch 2.10,
                          where DDP's AccumulateGrad hooks are not capturable; same bf16-grad -> fp32-buffer
                          semantics for ONE micro-batch
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional

import torch

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func

from .converter import load_checkpoint
from .data import (build_data_bundle, load_recipe, pack_batch, pack_batch_static, stretch_batch, token_ids,
                   tokens_per_step)
from .initialize import initialize_distributed
from .model import McoreOpts, WallOssMcore, model_provider


# --------------------------------------------------------------------------------------
# learning-rate schedule
# --------------------------------------------------------------------------------------
def warmup_cosine_lr_lambda(num_warmup: int, num_training: int, end_ratio: float):
    """Peak-normalised linear warm-up + cosine decay down to `end_ratio` of the peak, in LambdaLR form."""
    def lr_lambda(step):
        if step < num_warmup:
            init = 1.0 / (num_warmup + 1)
            return init + (1.0 - init) * step / num_warmup
        prog = min(1.0, (step - num_warmup) / max(1, num_training - num_warmup))
        return end_ratio + (1.0 - end_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return lr_lambda


def walk_optimizers(opt):
    """Yield the leaf torch optimizers of a (possibly chained) Megatron optimizer."""
    inner = getattr(opt, "chained_optimizers", None)
    if inner:
        for o in inner:
            yield from walk_optimizers(o)
    else:
        torch_opt = getattr(opt, "optimizer", None)
        yield torch_opt if torch_opt is not None else opt


class LambdaLRSchedule:
    """LambdaLR semantics on a (possibly chained) Megatron optimizer, which is not a torch Optimizer."""
    def __init__(self, opt, fn):
        self.groups = [(g, g["lr"]) for og in walk_optimizers(opt) for g in og.param_groups]
        self.fn, self.n = fn, 0
        self._apply()

    def _apply(self):
        f = self.fn(self.n)
        for g, base in self.groups:
            g["lr"] = base * f

    def step(self):
        self.n += 1
        self._apply()

    def get_last_lr(self):
        return [g["lr"] for g, _ in self.groups]


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
def model_options(args, lm_layers: int, vit_layers: int, fullatt_block_indexes) -> McoreOpts:
    """McoreOpts from the command line plus the depth recorded in the checkpoint's truncation_meta.json."""
    return McoreOpts(lm_layers=lm_layers, vit_layers=vit_layers, vit_fullatt=tuple(fullatt_block_indexes),
                     tp_size=args.tensor_model_parallel_size, sequence_parallel=args.sequence_parallel,
                     recompute_granularity=args.recompute_granularity,
                     recompute_modules=tuple(m for m in args.recompute_modules.split(",") if m),
                     attention_backend=args.attention_backend, fp8=args.fp8, fp8_recipe=args.fp8_recipe,
                     nvfp4=bool(getattr(args, "nvfp4", False)),
                     hif4=bool(getattr(args, "hif4", False)),
                     hif4_recipe=str(getattr(args, "hif4_recipe", "all_mot_vit")))


def load_model(model_config, opts: McoreOpts, vocab: int, tokens: Dict[str, int], ckpt: str):
    """model_provider() -> GPU -> fp32 action head -> load_checkpoint().  Returns (model, load statistics)."""
    model = model_provider(model_config, opts, vocab, tokens).cuda()
    # only the bf16 streams follow params_dtype; the action preprocessor stays fp32, as upstream
    for n, p in model.named_parameters():
        if n.startswith("action_preprocessor") and opts.action_fp32:
            p.data = p.data.float()
    stats = load_checkpoint(model, ckpt, tp_rank=parallel_state.get_tensor_model_parallel_rank(), tp_size=opts.tp_size)
    return model, stats


def get_model(args, recipe, data, ckpt: str, model_config):
    """Megatron-LM's get_model(): build the model for the recipe, move it to the GPU, load the checkpoint.
    Returns (model, McoreOpts, load statistics)."""
    with open(os.path.join(ckpt, "truncation_meta.json")) as f:
        meta = json.load(f)
    opts = model_options(args, len(meta["lm_layers"]), len(meta["vit_layers"]),
                         meta.get("fullatt_block_indexes", []))
    tokenizer = data["processor"].tokenizer
    model, stats = load_model(model_config, opts, len(tokenizer), token_ids(tokenizer), ckpt)
    return model, opts, stats


def make_ddp(model: WallOssMcore, opts: McoreOpts, grad_reduce_fp32: bool = True) -> DistributedDataParallel:
    """Megatron-Core DistributedDataParallel: fp32 (or bf16 with --bf16-grads) main_grad buffers on every
    parameter, gradients reduced after the last micro-batch of a step (overlap_grad_reduce=False)."""
    cfg = DistributedDataParallelConfig(grad_reduce_in_fp32=grad_reduce_fp32, overlap_grad_reduce=False,
                                        use_distributed_optimizer=False, bucket_size=None)
    return DistributedDataParallel(config=model.cfg_p, ddp_config=cfg, module=model)


def attach_main_grad_buffers(model: WallOssMcore, grad_reduce_fp32: bool = True) -> None:
    """The gradient buffers Megatron-Core DDP would manage, attached directly: for --cuda-graph manual, whose
    backward bypasses DDP's AccumulateGrad hooks.  Same semantics as the hook path for one micro-batch (each
    gradient is written into the main_grad buffer instead of being added to it)."""
    model.ddp_config = DistributedDataParallelConfig(grad_reduce_in_fp32=grad_reduce_fp32,
                                                     use_distributed_optimizer=False)
    dtype = torch.float32 if grad_reduce_fp32 else model.cfg_p.params_dtype
    for p in model.parameters():
        if p.requires_grad:
            p.main_grad = torch.zeros_like(p, dtype=dtype)
            p.grad_added_to_main_grad = False


# --------------------------------------------------------------------------------------
# optimizer
# --------------------------------------------------------------------------------------
def set_adamw_groups(opt, adamw_lr: float, adamw_weight_decay: float) -> Dict[str, int]:
    """Under --optimizer muon, give the AdamW-managed param groups their own lr / weight decay (Megatron-Core
    0.20.1 has ONE base lr for the whole Muon optimizer).  Returns the group / parameter counts."""
    info = {"muon_groups": 0, "adam_groups": 0, "muon_params": 0, "adam_params": 0}
    for og in walk_optimizers(opt):
        is_muon = "muon" in type(og).__name__.lower()
        for g in og.param_groups:
            g["max_lr"] = g["lr"] if is_muon else adamw_lr
            g["min_lr"] = None
            if not is_muon:
                g["weight_decay"] = adamw_weight_decay
            info["muon_groups" if is_muon else "adam_groups"] += 1
            info["muon_params" if is_muon else "adam_params"] += len(g["params"])
    return info


def get_optimizer(ddp_model, *, optimizer: str = "adam", lr: float = 5e-5, weight_decay: float = 1e-8,
                  betas=(0.9, 0.95), eps: float = 1e-8, clip_grad: float = 1.0, muon_lr: float = 0.004,
                  muon_momentum: float = 0.95, muon_weight_decay: float = 0.0, adamw_lr: float = 1e-3,
                  adamw_weight_decay: float = 0.01, adamw_betas=(0.9, 0.999), nesterov: bool = True,
                  params_dtype=torch.bfloat16, grad_reduce_fp32: bool = True,
                  optimizer_cuda_graph: bool = False):
    """Megatron-LM's optimizer setup (get_megatron_optimizer) for the two optimizers of the paper.

    adam  : AdamW on every parameter (the recipe's hyperparams.optimizer section).
    muon : Muon on the 2-D matrices, AdamW on everything else.  Parameters are routed by Megatron-Core's tags:
           the model marks the embedding `is_embedding_or_output_parameter` and the patch-embed table
           `use_muon = False`.  A Muon step is scaled by lr * sqrt(max(m, n)); the upstream baseline
           (D-Muon) scales by lr * 0.2 * sqrt(max(m, n)), so the equivalent lr is 0.2 x its muon_lr.
           The AdamW-managed groups get their own lr / weight decay afterwards (set_adamw_groups).
    Returns (optimizer, info)."""
    main_grads = torch.float32 if grad_reduce_fp32 else params_dtype
    common = dict(bf16=True, params_dtype=params_dtype, main_params_dtype=torch.float32, main_grads_dtype=main_grads,
                  clip_grad=clip_grad, use_distributed_optimizer=False, optimizer_cuda_graph=optimizer_cuda_graph)
    if optimizer == "adam":
        config = OptimizerConfig(optimizer="adam", lr=lr, weight_decay=weight_decay, adam_beta1=betas[0],
                                 adam_beta2=betas[1], adam_eps=eps, **common)
    elif optimizer == "muon":
        config = OptimizerConfig(optimizer="muon", lr=muon_lr, weight_decay=muon_weight_decay, min_lr=None,
                                 muon_momentum=muon_momentum, muon_nesterov=nesterov, muon_tp_mode="duplicated",
                                 muon_scalar_optimizer="adam", adam_beta1=adamw_betas[0], adam_beta2=adamw_betas[1],
                                 adam_eps=eps, decoupled_weight_decay=True, **common)
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}")
    opt = get_megatron_optimizer(config, [ddp_model])
    info = (set_adamw_groups(opt, adamw_lr, adamw_weight_decay) if optimizer == "muon"
            else {"groups": sum(len(og.param_groups) for og in walk_optimizers(opt)),
                  "params": sum(len(g["params"]) for og in walk_optimizers(opt) for g in og.param_groups)})
    return opt, info


# --------------------------------------------------------------------------------------
# the two hooks of Megatron-Core's forward-backward schedule
# --------------------------------------------------------------------------------------
def forward_step(data_iterator, model):
    """One micro-batch through the model.  Returns (model output, loss_func), as the schedule expects."""
    out = model(next(data_iterator))
    return out, loss_func


def loss_func(output: dict):
    """(loss to backpropagate, reduced loss for logging).  The schedule divides the loss tensor IN PLACE by the
    number of micro-batches, and under a CUDA graph every replay rewrites the tensors, so the logged value is a
    clone."""
    return output["loss"], output["flow_loss"].clone()


# --------------------------------------------------------------------------------------
# one optimizer step
# --------------------------------------------------------------------------------------
def _grad_norm_of(ret) -> float:
    """Gradient norm from Megatron-Core's optimizer.step() return value: (success, grad_norm, num_zeros), or
    one such triple per sub-optimizer of a chained optimizer."""
    while isinstance(ret, (tuple, list)):
        if len(ret) == 3 and not isinstance(ret[1], (tuple, list)):
            ret = ret[1]
            break
        ret = ret[-1] if ret else None
    return float(ret) if isinstance(ret, (int, float, torch.Tensor)) and ret is not None else float("nan")


def train_step(trainer: "Trainer"):
    """One optimizer step, in Megatron-LM's order: zero grads -> forward_backward_func -> finalize_model_grads ->
    optimizer.step() -> scheduler.step().  Returns the flow loss of the last micro-batch (nan with metrics off)."""
    batches = [trainer.next_batch() for _ in range(trainer.num_microbatches)]
    trainer.work = tokens_per_step(batches[0])
    if trainer.graph == "manual":
        last = trainer.manual_graph(batches)
    else:
        trainer.ddp.zero_grad_buffer()                 # Megatron-LM's train_step: DDP grad buffers first, then
        if trainer.optimizer is not None:
            trainer.optimizer.zero_grad()              # the optimizer's own .grad
        trainer._micro_idx = 0
        losses_reduced = trainer.forward_backward_func(
            forward_step_func=trainer.forward_step if trainer._te_mods else forward_step,
            data_iterator=iter([trainer.pack(b) for b in batches]),
            model=[trainer.ddp], num_microbatches=trainer.num_microbatches, seq_length=trainer.token_budget,
            micro_batch_size=trainer.micro_batch_size, decoder_seq_length=trainer.token_budget, forward_only=False)
        last = losses_reduced[-1] if losses_reduced else None      # loss_reduced of each micro-batch
        finalize_model_grads([trainer.ddp])
    if trainer.optimizer is not None:
        trainer.grad_norm = _grad_norm_of(trainer.optimizer.step())
        trainer.scheduler.step()
    trainer.iteration += 1
    if trainer.metrics and last is not None:
        trainer.loss = float(last)
    return trainer.loss


# --------------------------------------------------------------------------------------
# the trainer of one process
# --------------------------------------------------------------------------------------
class Trainer:
    """One training process: distributed state, data, model, DDP, optimizer, LR schedule and CUDA-graph state.
    `Trainer(args)` is this port's setup_model_and_optimizer; `train_step(trainer)` advances it."""

    def __init__(self, args, *, data=None, build_optimizer=True, metrics=True, probe_batches=48):
        self.args, self.metrics = args, metrics
        overrides = {}
        if args.micro_batch_size:
            overrides["hyperparams.batch_size_per_gpu"] = int(args.micro_batch_size)
        if args.num_workers is not None:
            overrides["data.num_workers"] = int(args.num_workers)
        if args.action_horizon:
            overrides["task.action_horizon"] = int(args.action_horizon)
        self.recipe = load_recipe(args.config, overrides, resolution=args.resolution)
        hp = self.recipe.hyperparams
        self.micro_batch_size = int(args.micro_batch_size or hp.batch_size_per_gpu)
        self.graph = args.cuda_graph
        self.fp8 = bool(args.fp8)
        self.nvfp4 = bool(getattr(args, "nvfp4", False))
        self.hif4 = bool(getattr(args, "hif4", False))
        if sum((self.fp8, self.nvfp4, self.hif4)) > 1:
            raise ValueError("--fp8, --nvfp4, and --hif4 are mutually exclusive")
        self.static = bool(args.static_shapes or self.graph or self.fp8 or self.nvfp4)

        # distributed state first: the model and the data loader both read the parallel state
        initialize_distributed(args.seed, args.tensor_model_parallel_size, shared_gpu=args.shared_gpu,
                               cudagraph_rng=bool(self.graph or args.optimizer_cuda_graph),
                               backend=args.distributed_backend)
        dp_rank, dp_size = parallel_state.get_data_parallel_rank(), parallel_state.get_data_parallel_world_size()
        if args.global_batch_size:
            per_micro = self.micro_batch_size * dp_size
            if args.global_batch_size % per_micro:
                raise ValueError(f"--global-batch-size {args.global_batch_size} is not a multiple of "
                                 f"micro-batch-size x data-parallel size ({per_micro})")
            self.num_microbatches = args.global_batch_size // per_micro
        else:
            self.num_microbatches = int(hp.gradient_accumulation_steps)
        if self.graph == "manual" and self.num_microbatches != 1:
            raise ValueError("--cuda-graph manual captures ONE micro-batch and overwrites main_grad; use "
                             "--cuda-graph full (torch >= 2.14) to accumulate inside a graph")
        if self.fp8 and self.graph:
            raise ValueError("--fp8 pads every batch to its own multiple of 16 prefix rows, so the shapes still "
                             "vary between batches: CUDA graphs cannot be combined with --fp8")

        # TP ranks must see identical batches, so the loader is sharded over data-parallel ranks only
        self.data = data or build_data_bundle(self.recipe, rank=dp_rank, world_size=dp_size, need_process_group=False)
        self.token_ids = token_ids(self.data["processor"].tokenizer)
        self.model, self.opts, self.load_stats = get_model(args, self.recipe, self.data, args.ckpt,
                                                           self.data["model_config"])
        self.grad_reduce_fp32 = not args.bf16_grads
        if self.graph == "manual":
            self.ddp = None
            attach_main_grad_buffers(self.model, self.grad_reduce_fp32)
        else:
            self.ddp = make_ddp(self.model, self.opts, self.grad_reduce_fp32)
            self.model.cfg_p.no_sync_func = self.ddp.no_sync       # grad reduce only after the last micro-batch

        opt = hp.optimizer
        lr = args.lr if args.lr is not None else opt.learning_rate
        wd = args.weight_decay if args.weight_decay is not None else opt.weight_decay
        clip = args.clip_grad if args.clip_grad is not None else opt.max_grad_norm
        self.optimizer, self.scheduler = None, None
        if build_optimizer:
            self.optimizer, self.optimizer_info = get_optimizer(
                self.ddp if self.ddp is not None else self.model, optimizer=args.optimizer, lr=lr,
                weight_decay=wd, betas=tuple(opt.betas), clip_grad=clip, muon_lr=args.muon_lr,
                muon_weight_decay=args.muon_weight_decay, adamw_lr=args.adamw_lr,
                adamw_weight_decay=args.adamw_weight_decay, grad_reduce_fp32=self.grad_reduce_fp32,
                optimizer_cuda_graph=args.optimizer_cuda_graph)
            sch = hp.scheduler
            end_ratio = float(sch.min_lr) / lr if getattr(sch, "min_lr", None) is not None else 0.1
            self.scheduler = LambdaLRSchedule(self.optimizer, warmup_cosine_lr_lambda(
                int(sch.num_warmup_steps or 0), int(sch.num_training_steps or 0), end_ratio))

        self.stretch = tuple(int(x) for x in args.stretch_prompt.split(",")) if args.stretch_prompt else None
        self.loader = self.data["bundle"].train_loader
        self.data["bundle"].set_epoch(0)
        self.it = iter(self.loader)

        # static shapes are what the CUDA graphs and fp8 need; without an explicit budget the loader is probed
        self.token_budget = int(args.token_budget) if args.token_budget else None
        self.sentence_budget = 0
        if self.static and not self.token_budget:
            mx, ms, mx_tp, ta_fixed = 0, 0, 0, 0
            for b in self._probe(probe_batches):
                am = b["attention_mask"].bool()
                act = b["moe_token_types"].bool() & am
                mx = max(mx, int(am.sum()))
                ms = max(ms, int(b["input_ids"].shape[1]))
                mx_tp = max(mx_tp, int((am & ~act).sum()))
                ta_fixed = int(act.sum())
                if self.nvfp4:
                    n_vit = int((b["image_grid_thw"][:, 0] * b["image_grid_thw"][:, 1] * b["image_grid_thw"][:, 2]).sum())
                    if n_vit % 32 != 0:
                        raise ValueError(f"--nvfp4 requires ViT patch token count ({n_vit}) % 32 == 0 on SM120 "
                                         f"(use micro-batch-size divisible by 4 at 256 px, or 448 px)")
            if self.nvfp4:
                # Exact Tp_bud % 32 == 0 + fixed Ta gives BOTH static shapes (CUDA-graph capturable!)
                # AND prefix rows divisible by 32 for SM120 cuBLASLt NVFP4 wgrad_gemm.
                tp_bud = int(math.ceil((mx_tp + 16) / 32) * 32)
                self.token_budget = tp_bud + ta_fixed
            else:
                self.token_budget = int(math.ceil(mx / 64) * 64) + (64 if self.fp8 else 0)   # fp8: slack to round the prefix stream up to a multiple of 16
            self.sentence_budget = int(math.ceil(ms / 8) * 8)
        self._te_mods = ([m for m in self.model.modules() if hasattr(m, "is_first_microbatch")]
                         if (self.fp8 or self.nvfp4 or self.hif4) else [])
        self._micro_idx = 0
        if self.graph == "full":
            from megatron.core.full_cuda_graph import FullCudaGraphWrapper
            self.forward_backward_func = FullCudaGraphWrapper(get_forward_backward_func(),
                                                              cuda_graph_warmup_steps=args.graph_warmup,
                                                              use_single_mempool=True)
        else:
            self.forward_backward_func = get_forward_backward_func()
        self._graph = self._static = self._static_tensors = self._static_loss = None
        self.loss, self.grad_norm, self.work, self.iteration = float("nan"), float("nan"), {}, 0
        self.info = {"optimizer": type(self.optimizer).__name__ if self.optimizer is not None else None,
                     "optimizer_groups": getattr(self, "optimizer_info", {}),
                     "micro_batch": self.micro_batch_size, "grad_accum": self.num_microbatches,
                     "n_params": sum(p.numel() for p in self.model.parameters()),
                     "lm_layers": self.opts.lm_layers, "vit_layers": self.opts.vit_layers,
                     "tp": args.tensor_model_parallel_size, "resolution": dict(self.recipe.data.resolution),
                     "lr": lr, "betas": tuple(opt.betas), "wd": wd, "clip": clip, "cuda_graph": self.graph,
                     "recompute": args.recompute_granularity, "fp8": args.fp8_recipe if args.fp8 else None,
                     "nvfp4": self.nvfp4, "hif4": getattr(args, "hif4_recipe", "all_mot_vit") if self.hif4 else None,
                     "token_budget": self.token_budget}

    # ---- data ---------------------------------------------------------------------------------
    def _augment(self, b):
        return stretch_batch(b, self.stretch) if self.stretch else b

    def _probe(self, n):
        """The next n loader batches (a separate iterator: the training iterator keeps its position)."""
        out = []
        for i, b in enumerate(self.loader):
            out.append(self._augment(b))
            if i + 1 >= n:
                break
        return out

    def next_batch(self):
        try:
            return self._augment(next(self.it))
        except StopIteration:
            self.it = iter(self.loader)
            return self._augment(next(self.it))

    def pack(self, b):
        """Collated batch -> model inputs: static shapes when a graph, fp8 or nvfp4 needs them, exact shapes otherwise."""
        if self.static:
            return pack_batch_static(b, self.token_ids, self.token_budget, self.sentence_budget, pad16=self.fp8)
        return pack_batch(b, self.token_ids)

    def forward_step(self, data_iterator, model):
        """Micro-batch forward hook with explicit TE `is_first_microbatch` weight-quantization caching across
        gradient-accumulation steps (MegatronModule.set_is_first_microbatch is a no-op under external te.autocast)."""
        flag = (self._micro_idx == 0)
        self._micro_idx += 1
        for tm in self._te_mods:
            tm.is_first_microbatch = flag
        out = model(next(data_iterator))
        return out, loss_func

    # ---- --cuda-graph manual ------------------------------------------------------------------
    def manual_graph(self, batches):
        """Whole-iteration CUDA graph on torch 2.10 (the PyTorch "whole network capture" recipe): static input
        buffers -> capture [forward -> autograd.grad -> main_grad.copy_] -> replay.  Returns the static flow-loss
        tensor (rewritten by every replay)."""
        new = self.pack(batches[0])
        if self._graph is None:
            self._static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in new.items()}
            self._static_tensors = {k: t for k, t in self._static.items() if torch.is_tensor(t)}
            self._params = [p for p in self.model.parameters() if p.requires_grad and hasattr(p, "main_grad")]

            def body():
                out = self.model(self._static)
                grads = torch.autograd.grad(out["loss"], self._params, allow_unused=True)
                for p, g in zip(self._params, grads):
                    if g is None:
                        p.main_grad.zero_()
                    else:
                        p.main_grad.copy_(g)
                return out["flow_loss"]

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    body()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._static_loss = body()               # nothing executes during the capture
            self._graph.replay()                         # so that this first step is a real one too
            torch.cuda.synchronize()
        else:
            for k, t in new.items():
                if torch.is_tensor(t):
                    self._static_tensors[k].copy_(t, non_blocking=True)
            self._graph.replay()
        return self._static_loss

    # ---- one step -----------------------------------------------------------------------------
    def step(self):
        return train_step(self)
