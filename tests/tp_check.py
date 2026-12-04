"""Tensor-parallel consistency: a forward pass of the model at --tensor-model-parallel-size 1 vs 2 on the same
synthetic batch, same weights, same flow-matching noise seed.  NCCL refuses two ranks on one CUDA device, so
TP=2 runs over gloo on a shared GPU: a mechanism check, no timing from this script.

usage:  python tests/tp_check.py --run --tensor-model-parallel-size 1 --out logs/tp_tp1.pt
        torchrun --standalone --nproc_per_node=2 tests/tp_check.py --run --tensor-model-parallel-size 2 --out logs/tp_tp2.pt
        python tests/tp_check.py --compare logs/tp_tp1.pt logs/tp_tp2.pt          (exit code != 0 on mismatch)
"""
import argparse
import json
import os
import sys

import torch

from common import CKPT, Checks, load_processors, recipe, rel_err, synthetic_batch  # noqa: E402  (same directory)
from wall_mcore.data import pack_batch, token_ids  # noqa: E402
from wall_mcore.initialize import initialize_distributed  # noqa: E402
from wall_mcore.model import McoreOpts  # noqa: E402
from wall_mcore.training import load_model  # noqa: E402

LIMITS = {"fp32": 1e-3, "bf16": 2e-2}               # max relative error; measured on the reference setup: 8e-5 / 7e-3
LIMIT_LOSS = {"fp32": 1e-5, "bf16": 2e-3}
KEYS = ("image_embeds", "hidden_p", "hidden_a")
ap = argparse.ArgumentParser()
ap.add_argument("--run", action="store_true", help="otherwise --compare")
ap.add_argument("--tensor-model-parallel-size", type=int, default=1)
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"], help="fp32: unfused attention; bf16: the benchmark's kernel path")
ap.add_argument("--out", default=None)
ap.add_argument("--compare", nargs=2, default=None, metavar=("TP1", "TPN"))
args = ap.parse_args()

if not args.run:
    c = Checks("tp")
    a, b = (torch.load(p, weights_only=False) for p in args.compare)
    for k in KEYS:
        e = rel_err(a[k], b[k])[0]
        print(f"{k:13s} rel={e:.3e} max={rel_err(a[k], b[k])[1]:.3e} |y|max={float(a[k].abs().max()):.3e}")
        c.le(f"{k} rel err (TP={a['tp']} vs {b['tp']})", e, LIMITS[a["dtype"]])
    la, lb = float(a["flow_loss"]), float(b["flow_loss"])
    print(f"flow_loss     {la:.6f} vs {lb:.6f}")
    c.le("flow loss rel err", abs(la - lb) / abs(la), LIMIT_LOSS[a["dtype"]])
    sys.exit(c.report())

DT = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
tp = args.tensor_model_parallel_size
initialize_distributed(0, tp, shared_gpu=True, backend="gloo" if tp > 1 else "auto")
rank = int(os.environ.get("RANK", "0"))
processor, model_config = load_processors(recipe())
tok = token_ids(processor.tokenizer)
with open(CKPT / "truncation_meta.json") as f:
    meta = json.load(f)
opts = McoreOpts(lm_layers=len(meta["lm_layers"]), vit_layers=len(meta["vit_layers"]),
                 vit_fullatt=tuple(meta["fullatt_block_indexes"]), tp_size=tp, params_dtype=DT,
                 attention_backend="unfused" if args.dtype == "fp32" else "auto",
                 bias_activation_fusion=(args.dtype == "bf16"))
model, stats = load_model(model_config, opts, len(processor.tokenizer), tok, str(CKPT))
model.train()
pb = pack_batch(synthetic_batch(tok, B=4, seed=0), tok)
pb["return_hidden"] = True
torch.manual_seed(100)                                # flow-matching noise / time, identical on every rank
out = model(pb)
torch.cuda.synchronize()
if rank == 0:
    assert args.out, "--out is required with --run"
    torch.save({k: out[k].detach().float().cpu() for k in KEYS + ("flow_loss",)} | {"tp": tp, "dtype": args.dtype}, args.out)
    print(f"[tp_check] tp={tp} dtype={args.dtype} loaded {stats['loaded']} uninitialised {stats['uninitialised']} "
          f"flow_loss={float(out['flow_loss']):.6f} -> {args.out}", flush=True)
torch.distributed.barrier()
