"""Data path.

(a) The data pipeline is the upstream project's own (LeRobot dataset, processors, collator), built from a
    recipe in its TrainConfig YAML schema -- `load_recipe` / `build_data_bundle`.
(b) Everything its model recomputes inside every forward (expert routing, M-RoPE index, ViT window index)
    is computed once per batch here instead, as plain index tensors: a collated batch goes in, the packed
    (THD) inputs of the Megatron-Core model come out (`pack_batch` / `pack_batch_static`).

`WALLX_ROOT` (default ~/codebase/wall-x) is the upstream checkout the pipeline is imported from.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, Optional

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALLX_ROOT = os.environ.get("WALLX_ROOT", os.path.expanduser("~/codebase/wall-x"))
if WALLX_ROOT not in sys.path:
    sys.path.insert(0, WALLX_ROOT)


def _ensure_video_reader():
    """torchvision >= 0.27 dropped torchvision.io.VideoReader, which LeRobot's "pyav" video backend is built on
    (decode_video_frames_torchvision).  On such a stack provide the same reader on top of PyAV directly, with
    torchvision's pyav semantics (key-frame seek backwards, pts in seconds, RGB CHW uint8 frames)."""
    import torchvision
    import torchvision.io as tvio
    if hasattr(tvio, "VideoReader"):
        return
    import av

    class VideoReader:
        def __init__(self, path, src_type="video", stream_index=0):
            assert src_type == "video"
            self.container = av.open(str(path))
            self._stream = self.container.streams.video[stream_index]

        def seek(self, pts, keyframes_only=False):
            self.container.seek(int(pts / self._stream.time_base), stream=self._stream, backward=True,
                                any_frame=not keyframes_only)

        def __iter__(self):
            for frame in self.container.decode(self._stream):
                data = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1).contiguous()
                yield {"data": data, "pts": float(frame.pts * frame.time_base), "time_base": frame.time_base}

    tvio.VideoReader = VideoReader
    torchvision.set_video_backend = lambda backend: None


_ensure_video_reader()

from wall_x.config.loader import load_config  # noqa: E402


# recipe keys that hold a path; a relative value is taken relative to the repository root
_PATH_KEYS = ("model.config_path", "model.processor_path", "model.pretrained_path",
              "data.lerobot_config.repo_id", "data.norm_stats_path")


def _set_dotted(raw: dict, key: str, value):
    node = raw
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def load_recipe(yaml_path: str, overrides: Optional[dict] = None, resolution: Optional[int] = None):
    """Load a recipe (upstream TrainConfig schema).

    overrides   dotted keys -> values applied to the raw YAML (same keys as the recipe)
    resolution  written to every camera of data.resolution
    Relative paths in the recipe are resolved against the repository root, so a recipe only needs
    `weights/wall-oss-0.5-T4` and `data/libero_10_no_noops`."""
    import yaml
    from wall_x.config.loader import _TrainConfigSafeLoader

    with open(yaml_path) as f:
        raw = yaml.load(f, Loader=_TrainConfigSafeLoader)
    changed = False
    for dotted in _PATH_KEYS:
        node = raw
        for p in dotted.split(".")[:-1]:
            node = node.get(p) if isinstance(node, dict) else None
            if node is None:
                break
        v = node.get(dotted.split(".")[-1]) if isinstance(node, dict) else None
        if isinstance(v, str) and v and not os.path.isabs(v) and os.path.exists(os.path.join(REPO_ROOT, v)):
            node[dotted.split(".")[-1]] = os.path.join(REPO_ROOT, v)
            changed = True
    for k, v in (overrides or {}).items():
        _set_dotted(raw, k, v)
        changed = True
    if resolution:
        for cam in raw["data"]["resolution"]:
            raw["data"]["resolution"][cam] = int(resolution)
        changed = True
    if not changed:
        return load_config(yaml_path)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(raw, f)
        tmp = f.name
    try:
        return load_config(tmp)
    finally:
        os.unlink(tmp)


def build_data_bundle(recipe, rank: int = 0, world_size: int = 1, need_process_group: bool = True):
    """What the upstream trainer does to load its data -- normalizers, processors, dataset, collator,
    train loader -- without building its model.  The loader reads torch.distributed ranks, so a process
    group must exist (`need_process_group=True` creates one; the Trainer passes its own data-parallel
    coordinates instead)."""
    import copy
    import logging

    if need_process_group and not torch.distributed.is_initialized():
        from .initialize import initialize_distributed
        initialize_distributed(0)
    from wall_x.data import BuildContext, build_data
    from wall_x.data.backends.lerobot.build import load_lerobot_normalizers
    from wall_x.trainer.adapters import ADAPTER_REGISTRY
    from wall_x.trainer.trainer_utils import load_wallx_processors_from_cfg

    loaded = load_lerobot_normalizers(recipe)
    normalizer_action, normalizer_propri = (loaded[0], loaded[1]) if loaded else (None, None)
    adapter = ADAPTER_REGISTRY[recipe.model_type](cfg=recipe, logger=logging.getLogger("wall_mcore"),
                                                  model_type=recipe.model_type)
    adapter.normalizer_action, adapter.normalizer_propri = normalizer_action, normalizer_propri
    procs = adapter.load_processor(None)
    model_config = adapter.build_model_config()
    ctx = BuildContext(
        rank=rank, world_size=world_size, processor=procs["processor"],
        tokenizer_mixin=procs.get("tokenizer_mixin"),
        normalizer_action=copy.deepcopy(normalizer_action),
        normalizer_propri=copy.deepcopy(normalizer_propri),
        model_config=model_config, resume_state=None,
    )
    # the upstream lerobot loader shards the dataset by torch.distributed.get_rank()/get_world_size() (not by
    # ctx); under TP every rank must hold the same shard, so present the DP coordinates instead (no-op at TP=1).
    _gr, _gw = torch.distributed.get_rank, torch.distributed.get_world_size
    if not need_process_group:
        from megatron.core import parallel_state
        torch.distributed.get_rank = lambda *a, **k: parallel_state.get_data_parallel_rank()
        torch.distributed.get_world_size = lambda *a, **k: parallel_state.get_data_parallel_world_size()
    try:
        bundle = build_data(recipe, ctx)
    finally:
        torch.distributed.get_rank, torch.distributed.get_world_size = _gr, _gw
    return {
        "bundle": bundle, "processor": procs["processor"], "model_config": model_config,
        "normalizer_action": normalizer_action, "normalizer_propri": normalizer_propri,
    }


def token_ids(tokenizer) -> Dict[str, int]:
    return {k: tokenizer.convert_tokens_to_ids(v) for k, v in
            {"action": "<|action|>", "propri": "<|propri|>", "image": "<|image_pad|>",
             "video": "<|video_pad|>", "vision_start": "<|vision_start|>", "vision_end": "<|vision_end|>"}.items()}


# ---------------------------------------------------------------------------------------------
# ViT index structures (cached per image-grid signature; identical to the upstream rot_pos_emb /
# get_window_index ordering, but computed once instead of every forward)
# ---------------------------------------------------------------------------------------------
_VIS_CACHE: Dict[tuple, dict] = {}


def vit_indices(grid_thw: torch.Tensor, window_size: int = 112, merge: int = 2, patch: int = 14):
    key = tuple(int(x) for x in grid_thw.reshape(-1).tolist())
    hit = _VIS_CACHE.get(key)
    if hit is not None:
        return hit
    unit = merge * merge
    win_m = window_size // merge // patch           # window size in merged tokens (4 for the released vision config)
    win_parts, cu_win, offset = [], [0], 0
    pos_parts = []
    for t, h, w in grid_thw.tolist():
        lh, lw = h // merge, w // merge
        # h/w position ids in merge-block order (upstream Qwen2_5_VisionTransformerPretrainedModel.rot_pos_emb)
        hp = torch.arange(h).unsqueeze(1).expand(-1, w).reshape(lh, merge, lw, merge).permute(0, 2, 1, 3).flatten()
        wp = torch.arange(w).unsqueeze(0).expand(h, -1).reshape(lh, merge, lw, merge).permute(0, 2, 1, 3).flatten()
        pos_parts.append(torch.stack([torch.zeros_like(hp), hp, wp], dim=-1).repeat(t, 1))
        # window index (upstream get_window_index)
        index = torch.arange(t * lh * lw).reshape(t, lh, lw)
        pad_h, pad_w = win_m - lh % win_m, win_m - lw % win_m
        nh, nw = (lh + pad_h) // win_m, (lw + pad_w) // win_m
        ip = torch.nn.functional.pad(index, (0, pad_w, 0, pad_h), value=-100)
        ip = ip.reshape(t, nh, win_m, nw, win_m).permute(0, 1, 3, 2, 4).reshape(t, nh * nw, win_m, win_m)
        seqlens = (ip != -100).sum([2, 3]).reshape(-1)
        ip = ip.reshape(-1)
        win_parts.append(ip[ip != -100] + offset)
        cu_win.extend((seqlens.cumsum(0) * unit + cu_win[-1]).tolist())
        offset += t * lh * lw
    win_idx = torch.cat(win_parts)
    win_inv = torch.argsort(win_idx)
    pos = torch.cat(pos_parts, dim=0)                                  # [P, 3] in original patch order
    grid = grid_thw.to(torch.int64)
    cu_img = [0] + torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).cumsum(0).tolist()
    cu_win_t = torch.tensor(cu_win, dtype=torch.int32)
    cu_img_t = torch.tensor(cu_img, dtype=torch.int32)
    out = {
        "win_idx": win_idx.to(torch.int64), "win_inv": win_inv.to(torch.int64),
        "vit_pos": pos.view(-1, unit, 3)[win_idx].reshape(-1, 3).t().contiguous().to(torch.int64),   # [3, P] window order
        "cu_win": cu_win_t, "max_win": int((cu_win_t[1:] - cu_win_t[:-1]).max()),
        "cu_img": cu_img_t, "max_img": int((cu_img_t[1:] - cu_img_t[:-1]).max()),
        "n_patches": int(win_idx.numel()),
    }
    _VIS_CACHE[key] = out
    return out


# ---------------------------------------------------------------------------------------------
# M-RoPE position ids (vectorised, host-sync free).  Same semantics as the upstream
# get_rope_index python fallback (= HF Qwen2-VL), image-only inputs with right padding.
# ---------------------------------------------------------------------------------------------
def rope_index_fast(input_ids: torch.Tensor, attention_mask: torch.Tensor, grid_thw: torch.Tensor,
                    image_token_id: int, merge: int = 2) -> torch.Tensor:
    """Returns [3, B, S] int64 position ids (t, h, w).  Pads get 1, like the reference."""
    B, S = input_ids.shape
    dev = input_ids.device
    grid = grid_thw.to(dev)
    n_img = (grid[:, 0] * grid[:, 1] * grid[:, 2]) // (merge * merge)      # [K] tokens per image
    hw, ww = grid[:, 1] // merge, grid[:, 2] // merge
    mx = torch.maximum(hw, ww)
    idx = torch.arange(S, device=dev)
    out = torch.ones(3, B, S, dtype=torch.long, device=dev)
    valid = attention_mask.to(dev).bool()
    img = (input_ids == image_token_id) & valid
    starts = img & ~torch.nn.functional.pad(img, (1, 0), value=False)[:, :-1]   # first token of each block
    c = 0                                                                     # running image counter (images of all samples are stacked in grid_thw)
    for b in range(B):
        s = starts[b].nonzero().squeeze(1)                                  # [K_b]
        kb = int(s.numel())
        if kb == 0:
            out[:, b] = torch.where(valid[b], idx[None].to(torch.long), out[:, b])
            continue
        nk, hk, wk, mk = n_img[c:c + kb], hw[c:c + kb], ww[c:c + kb], mx[c:c + kb]
        c += kb
        st = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), (s[:-1] + nk[:-1])])   # token index where image k's preceding text starts
        text_len = s - st
        base = torch.cumsum(text_len + mk, 0) - mk                            # st_idx_k + text_len_k
        seg = torch.zeros(S, device=dev, dtype=torch.long)
        for j in range(kb):
            seg = seg + (idx >= (s[j] + nk[j])).long()
        seg = torch.clamp(seg, max=kb)
        st_idx_tab = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), base + mk])   # [K+1]
        seg_start_tab = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), s + nk])   # [K+1]
        text_pos = st_idx_tab[seg] + (idx - seg_start_tab[seg])
        p = text_pos[None].expand(3, -1).clone()
        for j in range(kb):
            in_j = (idx >= s[j]) & (idx < (s[j] + nk[j]))
            r = idx - s[j]
            p[0] = torch.where(in_j, base[j].expand_as(idx), p[0])
            p[1] = torch.where(in_j, base[j] + torch.div(r, wk[j], rounding_mode="floor"), p[1])
            p[2] = torch.where(in_j, base[j] + r % wk[j], p[2])
        out[:, b] = torch.where(valid[b][None], p, out[:, b])
    return out


# ---------------------------------------------------------------------------------------------
# batch -> packed model inputs
# ---------------------------------------------------------------------------------------------
def pack_batch(batch: dict, tok: Dict[str, int], device="cuda") -> dict:
    """Everything the upstream model recomputes inside its forward (expert routing, rope index, window index)
    is computed here once, as plain index tensors.  Returns the collated batch plus the packed (THD) inputs of
    WallOssMcore: exact shapes, so not CUDA-graph capturable (see pack_batch_static)."""
    ids = batch["input_ids"].to(device)
    am = batch["attention_mask"].to(device).bool()
    act = batch["moe_token_types"].to(device).bool() & am
    pre = am & ~act
    B, S = ids.shape
    idx_p = pre.reshape(-1).nonzero().squeeze(1)          # flat (padded) positions of prefix tokens
    idx_a = act.reshape(-1).nonzero().squeeze(1)
    pk = am.reshape(-1).long().cumsum(0) - 1              # flat position -> row in the packed sequence
    pk_p, pk_a = pk[idx_p], pk[idx_a]
    lens = am.sum(1)
    cu_all = torch.zeros(B + 1, dtype=torch.int32, device=device)
    cu_all[1:] = lens.cumsum(0)
    grid = batch["image_grid_thw"]
    pos = rope_index_fast(ids, batch["attention_mask"], grid, tok["image"]).reshape(3, -1).to(torch.int64)
    out = dict(batch)
    out.update({
        "input_ids": ids,
        "pixel_values": batch["pixel_values"].to(device),
        "image_pos": (ids.reshape(-1) == tok["image"]).nonzero().squeeze(1),
        "propri_pos": (ids.reshape(-1) == tok["propri"]).nonzero().squeeze(1),
        "idx_p": idx_p, "idx_a": idx_a, "pk_p": pk_p, "pk_a": pk_a, "T_total": int(idx_p.numel() + idx_a.numel()),
        "pos_p": pos[:, idx_p].contiguous(), "pos_a": pos[:, idx_a].contiguous(),
        "cu_all": cu_all, "max_len": int(lens.max()),
    })
    for k in ("proprioception", "agent_pos_mask", "action_chunk", "dof_mask", "sample_time"):
        if batch.get(k) is not None:
            out[k] = batch[k].to(device)
    labels = batch.get("labels")
    if labels is not None:
        lab = labels.to(device)
        tgt = lab.reshape(-1)[idx_p + 1]                     # next-token targets of prefix rows
        rows = (tgt != -100).nonzero().squeeze(1)
        out["ce_rows"], out["ce_targets"] = rows, tgt[rows]
    else:
        out["ce_rows"], out["ce_targets"] = None, None
    vi = vit_indices(grid)
    out["win_idx"] = vi["win_idx"].to(device)
    out["win_inv"] = vi["win_inv"].to(device)
    out["vit_pos"] = vi["vit_pos"].to(device)
    from megatron.core.packed_seq_params import PackedSeqParams
    out["psp_win"] = PackedSeqParams(qkv_format="thd", cu_seqlens_q=vi["cu_win"].to(device),
                                     cu_seqlens_kv=vi["cu_win"].to(device),
                                     max_seqlen_q=vi["max_win"], max_seqlen_kv=vi["max_win"])
    out["psp_img"] = PackedSeqParams(qkv_format="thd", cu_seqlens_q=vi["cu_img"].to(device),
                                     cu_seqlens_kv=vi["cu_img"].to(device),
                                     max_seqlen_q=vi["max_img"], max_seqlen_kv=vi["max_img"])
    return out


def padding_stats(batch: dict) -> dict:
    """Padding waste of the collator's batch-max padding (the THD-packing scenario)."""
    am = batch["attention_mask"]
    B, S = am.shape
    valid = int(am.sum())
    return {"B": B, "S": int(S), "valid_tokens": valid, "padded_tokens": int(B * S - valid),
            "pad_fraction": float(1.0 - valid / (B * S))}


def pack_batch_static(batch: dict, tok: Dict[str, int], T_bud: int, S_bud: int = 0, device="cuda", pad16: bool = False) -> dict:
    """Like `pack_batch` but with static shapes (CUDA-graph capturable): the packed sequence is padded
    with dummy prefix tokens up to `T_bud` and input_ids to `S_bud` columns.  Dummies trail the last real
    token, so with causal attention they never enter the receptive field of any real token; their outputs
    are unused.  Returns a flat dict of tensors + ints (no PackedSeqParams objects).
    pad16: only as many dummy prefix tokens as round the prefix-stream length up to a multiple of 16 (fp8
    GEMM leading-dimension rule); the shapes then still vary between batches with the real prefix length, so
    fp8 batches are not graph-capturable."""
    out = pack_batch(batch, tok, device)
    T = out["T_total"]
    assert T <= T_bud, f"T_total {T} > budget {T_bud}"
    S = out["input_ids"].shape[1]
    if S_bud and S < S_bud:   # input_ids only feed the embedding gather at real positions; extra columns are inert
        out["input_ids"] = torch.nn.functional.pad(out["input_ids"], (0, S_bud - S))
    D = T_bud - T
    dev = out["idx_p"].device
    if D < 0:
        raise ValueError(T_bud)
    pad_p = min(D, (-(out["idx_p"].numel())) % 16) if pad16 else D   # dummy PREFIX tokens (fp8: T_p % 16 == 0;
    # without pad16 every dummy is a prefix token, as before); the rest, if any, forms a second trailing document
    idx_p = torch.cat([out["idx_p"], torch.zeros(pad_p, dtype=torch.long, device=dev)])
    pk_p = torch.cat([out["pk_p"], torch.arange(T, T + pad_p, device=dev)])
    pos_p = torch.cat([out["pos_p"], torch.zeros(3, pad_p, dtype=torch.long, device=dev)], dim=1)
    tail = [T_bud] if T + pad_p == T_bud else ([T + pad_p, T_bud] if pad_p > 0 else [T_bud])
    cu = torch.cat([out["cu_all"], torch.tensor(tail, dtype=torch.int32, device=dev)])
    flat = {k: out[k] for k in ("input_ids", "pixel_values", "image_pos", "propri_pos", "idx_a", "pk_a", "pos_a",
                                 "proprioception", "agent_pos_mask", "action_chunk", "dof_mask", "sample_time",
                                 "vit_pos", "win_idx", "win_inv")}
    flat.update(idx_p=idx_p, pk_p=pk_p, pos_p=pos_p, cu_all=cu, T_total=T_bud, max_len=T_bud,
                cu_win=out["psp_win"].cu_seqlens_q, max_win=out["psp_win"].max_seqlen_q,
                cu_img=out["psp_img"].cu_seqlens_q, max_img=out["psp_img"].max_seqlen_q,
                dataset_names=None, ce_rows=None, ce_targets=None, n_real=T)
    return flat


def tokens_per_step(batch: dict) -> dict:
    """Real (unpadded) work per optimizer micro-batch, for throughput normalisation."""
    am = batch["attention_mask"]
    grid = batch["image_grid_thw"]
    valid, (B, S) = int(am.sum()), tuple(am.shape)
    return {"text_tokens": valid, "vit_patches": int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum()),
            "samples": int(B), "pad_fraction": float(1.0 - valid / (B * S))}


def stretch_batch(batch: dict, factors, text_id: int = 220) -> dict:
    """Mixed-length prompt emulation for the packing scenario (throughput only): sample i receives
    factors[i % len(factors)] times its prompt length, i.e. extra text-type tokens are inserted at the start of
    its user turn -- the tensors a dataset whose samples carry short instructions vs. long system prompts /
    subtask descriptions would hand to the collator.  A batch-max-padding collator pads every sample to the longest
    (attention_mask = 0); the THD packing only sees the real tokens.  Everything else (images, action chunk,
    masks) is untouched, so a padded collator path treats it exactly like a real long-prompt sample."""
    B = batch["input_ids"].shape[0]
    f = ([int(x) for x in factors] * B)[:B]
    ids, am, tt = batch["input_ids"], batch["attention_mask"], batch["moe_token_types"]
    n = am.sum(1)
    special = ids.new_tensor([151655, 151652, 151653, 151665])   # <|image_pad|> <|vision_start|> <|vision_end|> <|propri|>
    extra = []
    for i, k in enumerate(f):
        ni = int(n[i])
        lang = int((~tt[i, :ni] & ~torch.isin(ids[i, :ni], special)).sum())      # language tokens only
        extra.append(lang * (k - 1))
    S = int(max(int(a) + e for a, e in zip(n.tolist(), extra)))
    new_ids = ids.new_full((ids.shape[0], S), 151643)             # right padding, like the recipe's collator
    new_am = am.new_zeros((ids.shape[0], S))
    new_tt = tt.new_zeros((ids.shape[0], S), dtype=tt.dtype)
    for i in range(ids.shape[0]):
        ni, ei = int(n[i]), extra[i]
        new_ids[i, 0] = ids[i, 0]                                  # <|im_start|>
        new_ids[i, 1:1 + ei] = text_id                             # " " tokens: content is irrelevant to compute
        new_ids[i, 1 + ei:ni + ei] = ids[i, 1:ni]
        new_am[i, :ni + ei] = 1
        new_tt[i, :1 + ei] = False
        new_tt[i, 1 + ei:ni + ei] = tt[i, 1:ni]
    out = {k: v for k, v in batch.items()}
    out.update(input_ids=new_ids, attention_mask=new_am, moe_token_types=new_tt)
    return type(batch)(out) if type(batch) is not dict else out
