"""End-to-end smoke test of the Trainer (Megatron-Core schedule -> DDP -> optimizer -> LR schedule) on real
LIBERO batches, or with --synthetic on a batch of the same structure with random content (no dataset needed):
build, load, a few optimizer steps with AdamW and with Muon, in the requested execution mode.  Also the
"mcore only" guard: the package imports no FSDP / D-Muon code.

usage:  torchrun --standalone --nproc_per_node=1 tests/smoke_model.py [--synthetic] [--cuda-graph manual|full]
"""
import argparse
import gc
import os
import re
import sys
import time

import torch
from safetensors import safe_open

from common import CKPT, REPO, Checks, load_processors, recipe, synthetic_batch  # noqa: E402  (same directory)
from wall_mcore.arguments import add_train_args, parse_args  # noqa: E402
from wall_mcore.data import token_ids  # noqa: E402
from wall_mcore.training import Trainer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", action="store_true", help="random-content batch instead of the dataset")
ap.add_argument("--cuda-graph", default=None, choices=[None, "manual", "full"])
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--micro-batch-size", type=int, default=4)
ap.add_argument("--global-batch-size", type=int, default=4)
args = ap.parse_args()
c = Checks(f"model[graph={args.cuda_graph or 'eager'}]")
ns = parse_args(add_train_args(argparse.ArgumentParser(prog="smoke_model")), [
    "--micro-batch-size", str(args.micro_batch_size), "--global-batch-size", str(args.global_batch_size),
    "--num-workers", "0", "--cuda-graph", args.cuda_graph or "manual"] if args.cuda_graph else [
    "--micro-batch-size", str(args.micro_batch_size), "--global-batch-size", str(args.global_batch_size),
    "--num-workers", "0"])

data = None
if args.synthetic:
    processor, model_config = load_processors(recipe())
    tok = token_ids(processor.tokenizer)

    class _ListBundle:                                                   # stands in for the upstream data bundle
        def __init__(self, batches):
            self.train_loader = batches

        def set_epoch(self, epoch):
            pass

    data = {"bundle": _ListBundle([synthetic_batch(tok, B=args.micro_batch_size, seed=i) for i in range(8)]),
            "processor": processor, "model_config": model_config}

with safe_open(os.path.join(str(CKPT), "model.safetensors"), "pt", device="cpu") as f:
    n_ckpt = sum(f.get_tensor(k).numel() for k in f.keys())
N_PARAMS = {4: 783_891_712, 1: 460_095_232, 2: 568_027_392}       # as recorded in results/*.json of the paper;
# smaller than the checkpoint: the embedding table is resized to the tokenizer vocab, the ViT MLP width is padded

for optimizer in ("adam", "muon"):
    ns.optimizer = optimizer
    t0 = time.time()
    tr = Trainer(ns, data=data)
    data = data or tr.data                                               # one data bundle for every Trainer
    build_s = time.time() - t0
    c.true(f"[{optimizer}] checkpoint fully loaded", tr.load_stats["loaded"] > 0 and not tr.load_stats["missing"]
           and not tr.load_stats["uninitialised"], f"{tr.load_stats['loaded']} tensors in {build_s:.1f}s")
    c.true(f"[{optimizer}] parameter count", tr.info["n_params"] == N_PARAMS[tr.opts.lm_layers],
           f"{tr.info['n_params']:,} (checkpoint tensors: {n_ckpt:,})")
    if optimizer == "muon":
        gi = tr.info["optimizer_groups"]
        c.true("[muon] routing: matrices -> Muon, the rest -> AdamW", gi["muon_groups"] > 0 and gi["adam_groups"] > 0
               and gi["muon_params"] + gi["adam_params"] == sum(1 for _ in tr.model.parameters()),
               f"Muon {gi['muon_groups']} groups / {gi['muon_params']} tensors, AdamW {gi['adam_groups']} groups / {gi['adam_params']} tensors")
        c.true("[muon] embedding and patch table are not Muon-managed", tr.model.embed.weight.is_embedding_or_output_parameter
               and tr.model.visual.patch_w.use_muon is False)
    before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
    losses, grad_norms = [], []
    for i in range(args.steps):
        losses.append(float(tr.step()))
        grad_norms.append(tr.grad_norm)
        c.true(f"[{optimizer}] step {i + 1}: finite loss", 0.0 < losses[-1] < 100.0, f"loss {losses[-1]:.4f}")
    torch.cuda.synchronize()
    moved = sum(1 for n, p in tr.model.named_parameters() if not torch.equal(p.detach(), before[n]))
    c.true(f"[{optimizer}] optimizer updates the parameters", moved > 0, f"{moved} parameter tensors changed")
    c.true(f"[{optimizer}] gradient norm finite", all(0 < g < 1e4 for g in grad_norms), f"{[round(g, 3) for g in grad_norms]}")
    lr0 = tr.scheduler.get_last_lr()[0]
    c.true(f"[{optimizer}] LR schedule", 0 < lr0 <= tr.info["lr"], f"lr after {args.steps} steps = {lr0:.3e} (peak {tr.info['lr']:.1e})")
    print(f"   {optimizer}: losses {[round(x, 4) for x in losses]}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"token budget {tr.token_budget}", flush=True)
    del tr
    # the model / DDP / schedule objects reference each other (model config -> ddp.no_sync -> model), so dropping the
    # Trainer alone leaves its ~7 GiB in cycles until the cyclic collector runs; collect now, or the next Trainer
    # does not fit on the GPU (on WSL that shows up as "CUDA driver error: device not ready", not as OOM)
    gc.collect()
    torch.cuda.empty_cache()

banned = sorted(m for m in sys.modules if m.startswith("dmuon"))
c.true("no D-Muon module is imported", not banned, ", ".join(banned) or "clean")
offenders = [p.name for p in (REPO / "wall_mcore").glob("*.py") if re.search(r"fsdp|dmuon", p.read_text(encoding="utf-8"), re.I)]
c.true("the package contains no FSDP / D-Muon code", not offenders, ", ".join(offenders) or "clean")
sys.exit(c.report())
