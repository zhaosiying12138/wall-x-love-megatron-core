"""Shared helpers of the test scripts: paths, recipes, real and synthetic batches, a pass/fail ledger.

Everything is resolved relative to the repository.  $WALLX_ROOT = the upstream checkout (data pipeline and
reference model), $WXLM_CKPT = the depth-truncated checkpoint, $WXLM_CONFIG = the recipe.
"""
import logging
import os
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.ERROR)

import torch  # noqa: E402

from wall_mcore.data import build_data_bundle, load_recipe  # noqa: E402

UPSTREAM = os.environ.get("WALLX_ROOT", os.path.expanduser("~/codebase/wall-x"))
CKPT = Path(os.environ.get("WXLM_CKPT", REPO / "weights" / "wall-oss-0.5-T4"))
CONFIG = Path(os.environ.get("WXLM_CONFIG", REPO / "configs" / "libero_t4.yaml"))


def recipe(**overrides):
    """The LIBERO recipe as the tests need it (no worker processes) plus dotted-key overrides."""
    ov = {"data.num_workers": 0}
    ov.update(overrides)
    return load_recipe(str(CONFIG), ov)


def load_processors(rcp):
    """Processor / tokenizer and model config of a recipe: the model side of build_data_bundle, no dataset."""
    from wall_x.trainer.adapters import ADAPTER_REGISTRY
    adapter = ADAPTER_REGISTRY[rcp.model_type](cfg=rcp, logger=logging.getLogger("tests"), model_type=rcp.model_type)
    procs = adapter.load_processor(None)
    return procs["processor"], adapter.build_model_config()


def test_bundle(rcp=None, backend="gloo"):
    """The data bundle of the recipe on CPU (processor, tokenizer, normalizers, dataset, loader)."""
    from wall_mcore.initialize import initialize_distributed
    if not torch.distributed.is_initialized():
        initialize_distributed(0, backend=backend)
    return build_data_bundle(rcp or recipe(), need_process_group=False)


def take_batches(d, n):
    """The first n batches of epoch 0 of a bundle (deterministic data order)."""
    d["bundle"].set_epoch(0)
    out = []
    for i, b in enumerate(d["bundle"].train_loader):
        out.append(b)
        if i + 1 >= n:
            break
    return out


def first_batches(n, rcp=None, backend="gloo"):
    """The first n batches of epoch 0, straight from the data pipeline."""
    return take_batches(test_bundle(rcp, backend), n)


def synthetic_batch(tok, B=4, A=10, D=26, views=((18, 18), (18, 18)), seed=0):
    """The structure of a collated LIBERO batch with random content (no dataset needed): per sample
    [text, <vision_start>, image, <vision_end>] per view in `views` ((h, w) patch grid), text, <propri>, text,
    <action> x A; right-padded.  `tok` = token ids (wall_mcore.data.token_ids).  Returns a plain dict."""
    g = torch.Generator().manual_seed(seed)
    rand_ids = lambda n: torch.randint(1000, 150000, (n,), generator=g).tolist()  # noqa: E731
    per_view = [(h // 2) * (w // 2) for h, w in views]                 # image tokens of a view (2x2 merge)
    VS, VE = tok["vision_start"], tok["vision_end"]
    seqs = []
    for b in range(B):
        seq = rand_ids(20 + b)
        for n in per_view:
            seq += [VS] + [tok["image"]] * n + [VE]
        seq += rand_ids(6) + [tok["propri"]] + rand_ids(7) + [tok["action"]] * A
        seqs.append(seq)
    S = max(len(s) for s in seqs)
    ids = torch.full((B, S), 151643, dtype=torch.long)                 # <|endoftext|> padding
    am = torch.zeros(B, S, dtype=torch.long)
    for b, seq in enumerate(seqs):
        ids[b, :len(seq)] = torch.tensor(seq)
        am[b, :len(seq)] = 1
    batch = {
        "input_ids": ids, "attention_mask": am, "moe_token_types": ids == tok["action"],
        "pixel_values": torch.randn(B * sum(h * w for h, w in views), 3 * 2 * 14 * 14, generator=g),
        "image_grid_thw": torch.tensor([[1, h, w] for _ in range(B) for h, w in views], dtype=torch.long),
        "proprioception": torch.randn(B, 1, D, generator=g),
        "agent_pos_mask": torch.cat([torch.ones(B, 1, 8), torch.zeros(B, 1, 18)], -1),       # 8 real state dims
        "action_chunk": torch.rand(B, A, D, generator=g) * 2 - 1,
        "dof_mask": torch.cat([torch.ones(B, A, 7), torch.zeros(B, A, 19)], -1),              # 7 real action dims
        "sample_time": torch.rand(B, generator=g), "dataset_names": ["libero"] * B, "labels": None,
    }
    batch["action_chunk"][:, :, 7:] = 0.0                             # padded action dims carry no target
    return batch


def rel_err(a, b):
    """(relative L2 error, max absolute error) of a against reference b."""
    a, b = a.float(), b.float()
    return ((a - b).norm() / (b.norm() + 1e-12)).item(), (a - b).abs().max().item()


def cosine(a, b):
    return float((a.float() * b.float()).sum() / (a.float().norm() * b.float().norm() + 1e-30))


class Checks:
    """Pass / fail ledger: every check states its value and its threshold; the exit code is non-zero on failure."""

    def __init__(self, name):
        self.name, self.failed, self.n = name, 0, 0

    def _add(self, what, ok, text):
        self.n += 1
        self.failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {self.name}: {what}: {text}", flush=True)

    def le(self, what, value, limit):          # value <= limit
        self._add(what, value <= limit, f"{value:.3e} <= {limit:.1e}")

    def ge(self, what, value, limit):          # value >= limit
        self._add(what, value >= limit, f"{value:.6f} >= {limit}")

    def true(self, what, ok, text=""):
        self._add(what, bool(ok), text or str(ok))

    def report(self):
        print(f"== {self.name}: {self.n - self.failed}/{self.n} checks passed"
              + ("" if not self.failed else " -- FAILED"), flush=True)
        return 1 if self.failed else 0
