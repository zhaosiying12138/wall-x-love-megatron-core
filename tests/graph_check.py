"""Correctness of the CUDA-graph modes against the eager path on the same static-shape batch with the SAME
flow-matching noise: flow loss and every parameter's fp32 main_grad.

  --cuda-graph manual : torch.cuda.graph around [forward -> autograd.grad -> main_grad.copy_] (torch 2.10)
  --cuda-graph full   : Megatron-Core FullCudaGraphWrapper around the forward-backward schedule (torch >= 2.14)

A CUDA graph owns its RNG state: a replay does not reproduce the random stream of an eager run from the same
seed (PyTorch advances the graph's philox offsets per replay).  So the comparison injects the noise the graph
actually used (ActionProcessor.noise) into the eager run by intercepting torch.randn_like.

usage:  torchrun --standalone --nproc_per_node=1 tests/graph_check.py --cuda-graph manual|full
"""
import argparse
import sys

import torch

from common import Checks, cosine  # noqa: E402  (same directory)
from wall_mcore.arguments import add_train_args, parse_args  # noqa: E402
from wall_mcore.training import Trainer, forward_step  # noqa: E402

LIMITS = {"loss_rel": 1e-4, "grad_cos": 0.9999}       # measured on the reference setup: 0.0 / 0.999998 (manual), 0.0 / 1.000000 (full)
ap = argparse.ArgumentParser()
ap.add_argument("--cuda-graph", required=True, choices=["manual", "full"])
graph_mode = ap.parse_args().cuda_graph
c = Checks(f"graph[{graph_mode}]")


def make(mode, data=None):
    """A Trainer without optimizer on the LIBERO recipe (micro-batch 4); mode None = eager with static shapes."""
    argv = ["--micro-batch-size", "4", "--global-batch-size", "4", "--num-workers", "0"]
    argv += ["--cuda-graph", mode] if mode else ["--static-shapes"]
    return Trainer(parse_args(add_train_args(argparse.ArgumentParser(prog="graph_check")), argv), data=data,
                   build_optimizer=False)


def grad_state(model):
    return {n: p.main_grad.detach().clone().float() for n, p in model.named_parameters()
            if getattr(p, "main_grad", None) is not None}


def zero_main_grads(model):
    for p in model.parameters():
        if getattr(p, "main_grad", None) is not None:
            p.main_grad.zero_()


graph = make(graph_mode)
batch = graph.next_batch()
if graph_mode == "manual":
    graph.manual_graph([batch])                       # warm-up + capture (nothing executes during the capture)
    zero_main_grads(graph.model)
    loss_g = graph.manual_graph([batch])              # replay
else:
    def call():
        graph.ddp.zero_grad_buffer()
        torch.manual_seed(7)
        res = graph.forward_backward_func(
            forward_step_func=forward_step, data_iterator=iter([graph.pack(batch)]), model=[graph.ddp],
            num_microbatches=1, seq_length=graph.token_budget, micro_batch_size=graph.micro_batch_size,
            decoder_seq_length=graph.token_budget, forward_only=False)
        return res[-1]                                # loss_reduced of the micro-batch (a static graph tensor)

    for _ in range(graph.forward_backward_func.cuda_graph_warmup_steps):
        call()                                        # eager warm-up iterations
    call()                                            # the capture iteration
    zero_main_grads(graph.model)
    loss_g = call()                                   # replay
torch.cuda.synchronize()
g_g = grad_state(graph.model)
noise_g = graph.model.action_preprocessor.noise.detach().clone()
c.true("noise tensor has the action-chunk shape", tuple(noise_g.shape) == tuple(batch["action_chunk"].shape),
       f"{tuple(noise_g.shape)} vs {tuple(batch['action_chunk'].shape)}")

# ---- eager reference with the identical noise (same data bundle, same static budget)
eager = make(None, graph.data)
c.true("same static budget", graph.token_budget == eager.token_budget and graph.sentence_budget == eager.sentence_budget,
       f"{graph.token_budget} / {graph.sentence_budget}")
pb = eager.pack(batch)
_orig_randn_like = torch.randn_like


def _randn_like(x, *a, **k):
    if x.is_cuda and tuple(x.shape) == tuple(noise_g.shape) and x.dtype == torch.float32:
        return noise_g.clone()
    return _orig_randn_like(x, *a, **k)


torch.randn_like = _randn_like
try:
    eager.ddp.zero_grad_buffer()
    out_e = eager.ddp(pb)
    out_e["loss"].backward()                          # DDP hooks: bf16 grad -> fp32 main_grad
finally:
    torch.randn_like = _orig_randn_like
torch.cuda.synchronize()
g_e = grad_state(eager.model)

rows = []
for n in g_e:
    if n in g_g and not (g_g[n].norm() == 0 and g_e[n].norm() == 0):
        a, b = g_g[n], g_e[n]
        rows.append((n, cosine(a, b), float((a - b).norm() / (b.norm() + 1e-30))))
rows.sort(key=lambda r: r[1])
le, lg = float(out_e["flow_loss"]), float(loss_g)
print(f"graph[{graph_mode}] torch={torch.__version__} token_budget={eager.token_budget} params compared={len(rows)} "
      f"loss eager={le:.6f} graph={lg:.6f} rel={abs(lg - le) / le:.2e}")
cos, rel = [r[1] for r in rows], [r[2] for r in rows]
print(f"graph[{graph_mode}] grad cos min={min(cos):.6f} mean={sum(cos) / len(cos):.6f} | rel diff max={max(rel):.2e} "
      f"mean={sum(rel) / len(rel):.2e}")
for n, cs, rr in [r for r in rows if r[1] < 0.9999][:8]:
    print(f"   {n:48s} cos={cs:.6f} rel={rr:.2e}")
c.true("gradients compared", len(rows) > 50, f"{len(rows)} parameter tensors")
c.le("flow loss rel err", abs(lg - le) / le, LIMITS["loss_rel"])
c.ge("grad cosine (min over parameters)", min(cos), LIMITS["grad_cos"])
sys.exit(c.report())
