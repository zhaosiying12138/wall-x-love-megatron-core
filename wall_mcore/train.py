"""Training CLI.

    torchrun --standalone --nproc_per_node=1 -m wall_mcore.train --train-iters 400 \\
        --micro-batch-size 4 --global-batch-size 16 --out runs/libero_t4.json

Logs the flow loss every --log-interval iterations (Megatron-LM's --log-interval), writes the per-iteration
loss / step time to --out and optionally saves the trained weights (--save; this port's parameter layout,
not convertible back to the upstream layout).
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from . import harness
from .arguments import add_train_args, parse_args
from .training import Trainer


def main():
    args = parse_args(add_train_args(argparse.ArgumentParser(prog="python -m wall_mcore.train")))
    rank = int(os.environ.get("RANK", "0"))
    trainer = Trainer(args)
    rows = []
    for it in range(1, args.train_iters + 1):
        t0 = time.perf_counter()
        loss = trainer.step()
        rows.append({"iter": it, "loss": loss, "grad_norm": trainer.grad_norm,
                     "lr": trainer.scheduler.get_last_lr()[0] if trainer.scheduler else None,
                     "step_s": time.perf_counter() - t0})
        if rank == 0 and (it == 1 or it % args.log_interval == 0):
            print(f"[train] iter {it}/{args.train_iters} loss {loss:.4f} ({rows[-1]['step_s'] * 1e3:.0f} ms/step)",
                  flush=True)
    if rank == 0:
        if args.out:
            harness.dump({"args": vars(args), "info": trainer.info, "train": rows}, args.out)
        if args.save:
            os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
            torch.save(trainer.model.state_dict(), args.save)
            print(f"[train] saved {args.save}", flush=True)


if __name__ == "__main__":
    main()
