"""CPU-only unit tests of wall_mcore.data against the upstream reference code (no model, no GPU compute):

  * M-RoPE position ids (rope_index_fast)            == upstream get_rope_index (python fallback)
  * ViT window index and 2-D positions (vit_indices) == upstream get_window_index + rot_pos_emb
  * pack_batch / pack_batch_static invariants: every valid token lands in exactly one packed row, a static
    batch keeps its shapes across batches and its dummy rows never precede a real one
  * stretch_batch (mixed-length prompt emulation) only inserts text

usage:  python tests/test_data.py        (needs the upstream checkout and the LIBERO dataset)
"""
import sys
import types

import torch

from common import Checks, synthetic_batch, take_batches, test_bundle  # noqa: E402  (same directory)
from wall_mcore.data import pack_batch, pack_batch_static, padding_stats, rope_index_fast, stretch_batch, token_ids, vit_indices  # noqa: E402

c = Checks("data")

# ----------------------------------------------------------------------------------------------
# 1. ViT window index / 2-D positions vs the upstream implementation
# ----------------------------------------------------------------------------------------------
from wall_x.model.qact.qwen2_5 import modeling_qwen2_5_vl as up  # noqa: E402

ViT = up.Qwen2_5_VisionTransformerPretrainedModel
GRID_CASES = [[1, 18, 18], [1, 32, 32], [1, 24, 24], [1, 18, 18, 1, 18, 18, 1, 32, 32], [2, 16, 20], [1, 6, 10]]
for case in GRID_CASES:
    grid = torch.tensor(case, dtype=torch.long).reshape(-1, 3)
    # a stub "self" for the two upstream methods: the rotary table maps a grid position to itself, so the
    # upstream output is the (h, w) grid position of every patch, in original patch order
    stub = types.SimpleNamespace(window_size=112, spatial_merge_size=2, patch_size=14, spatial_merge_unit=4,
                                 rotary_pos_emb=lambda m: torch.arange(int(m))[:, None].expand(int(m), 4).clone())
    hw = ViT.rot_pos_emb(stub, grid)                                   # [P, 8] = [h x4 | w x4], P = patches
    h_ref, w_ref = hw[:, 0], hw[:, 4]
    win_ref, cu_ref = ViT.get_window_index(stub, grid)                # window index in units of 2x2 merged tokens
    vi = vit_indices(grid)
    c.true(f"vit window index {case}", torch.equal(vi["win_idx"], win_ref),
           f"index equal over {vi['n_patches']} patches")
    c.true(f"vit cu_seqlens {case}", vi["cu_win"].tolist() == [int(x) for x in cu_ref])
    # window_index enumerates 2x2 groups: the upstream gathers hidden_states.reshape(-1, 4, h)[window_index]
    c.true(f"vit 2-D positions {case}", torch.equal(vi["vit_pos"][1], h_ref.view(-1, 4)[vi["win_idx"]].reshape(-1))
           and torch.equal(vi["vit_pos"][2], w_ref.view(-1, 4)[vi["win_idx"]].reshape(-1))
           and int(vi["vit_pos"][0].abs().sum()) == 0)
    c.true(f"vit inverse {case}", torch.equal(vi["win_idx"][vi["win_inv"]], torch.arange(vi["n_patches"])))
    per_frame = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0])   # global attention: one segment per frame
    c.true(f"vit image cu_seqlens {case}", vi["cu_img"].tolist() == [0] + per_frame.cumsum(0).tolist()
           and int(per_frame.max()) == vi["max_img"])
    win_len = (vi["cu_win"][1:] - vi["cu_win"][:-1])
    c.true(f"vit window padding {case}", int(win_len.max()) == vi["max_win"] and bool((win_len % 4 == 0).all()),
           f"max window {vi['max_win']} patches, every window a multiple of 4 (2x2 merge)")

# ----------------------------------------------------------------------------------------------
# 2. M-RoPE position ids vs the upstream implementation
# ----------------------------------------------------------------------------------------------
from wall_x.model.core.ops import get_rope_index  # noqa: E402


def rope_ref(ids, am, grid, tok):
    # the op proxy's own __call__ path is for CUDA tensors only (on CPU tensors it returns uninitialised
    # memory), so the reference is its python fallback, i.e. the HF Qwen2.5-VL algorithm
    pos, _ = get_rope_index._pytorch_fallback(ids, grid, None, None, am, 2, tok["image"], tok["video"],
                                              tok["vision_start"], 2)
    return pos.to(torch.int64)


d = test_bundle()                                                     # processor + tokenizer (reads no batch)
tok = token_ids(d["processor"].tokenizer)
c.true("special tokens", all(v is not None and 0 <= v < 200000 for v in tok.values()), str(tok))

cases = [synthetic_batch(tok, B=4, seed=0), synthetic_batch(tok, B=3, A=8, views=((32, 32), (32, 32)), seed=1),
         synthetic_batch(tok, B=2, views=((18, 18), (24, 24), (18, 18)), seed=2)] + take_batches(d, 2)
for i, b in enumerate(cases):
    ids, am, grid = b["input_ids"], b["attention_mask"], b["image_grid_thw"].reshape(-1, 3)
    ref = rope_ref(ids, am, grid, tok)
    fast = rope_index_fast(ids, am, grid, tok["image"], 2)
    c.true(f"mrope position ids batch {i}", torch.equal(fast, ref), f"shape {tuple(fast.shape)}")
    if i == len(cases) - 1:                                           # a real batch: positions grow with the text
        text0 = am[0].bool() & (ids[0] != tok["image"])
        c.true("mrope real batch", int(ref[1].max()) >= int(text0.sum()) - 1 and int((ids == tok["image"]).sum()) > 0,
               f"max h position {int(ref[1].max())}, image tokens {int((ids == tok['image']).sum())}")

# ----------------------------------------------------------------------------------------------
# 3. pack_batch / pack_batch_static invariants
# ----------------------------------------------------------------------------------------------
def check_pack(b, name):
    pb = pack_batch(b, tok, device="cpu")
    am = b["attention_mask"].bool()
    B, S = am.shape
    T = int(am.sum())
    c.true(f"pack rows {name}", pb["T_total"] == T == pb["idx_p"].numel() + pb["idx_a"].numel())
    rows = torch.cat([pb["pk_p"], pb["pk_a"]])
    c.true(f"pack bijection {name}", torch.equal(rows.sort().values, torch.arange(T)),
           "pk_p + pk_a is a permutation of range(T_total)")
    flat_valid = am.reshape(-1).nonzero().squeeze(1)
    c.true(f"pack covers valid tokens {name}", torch.equal(torch.cat([pb["idx_p"], pb["idx_a"]]).sort().values, flat_valid))
    c.true(f"pack expert split {name}",
           bool((b["moe_token_types"].reshape(-1)[pb["idx_a"]] == 1).all()) and bool((b["moe_token_types"].reshape(-1)[pb["idx_p"]] == 0).all()))
    c.true(f"pack cu_seqlens {name}", pb["cu_all"].tolist() == [0] + am.sum(1).cumsum(0).tolist()
           and pb["max_len"] == int(am.sum(1).max()))
    pos = rope_index_fast(b["input_ids"], b["attention_mask"], b["image_grid_thw"], tok["image"], 2).reshape(3, -1)
    c.true(f"pack positions {name}", torch.equal(pb["pos_p"], pos[:, pb["idx_p"]]) and torch.equal(pb["pos_a"], pos[:, pb["idx_a"]]))
    c.true(f"pack image positions {name}", torch.equal(pb["image_pos"], (b["input_ids"].reshape(-1) == tok["image"]).nonzero().squeeze(1))
           and pb["image_pos"].numel() * 4 == int((b["image_grid_thw"][:, 0] * b["image_grid_thw"][:, 1] * b["image_grid_thw"][:, 2]).sum()))
    return pb


packed = [check_pack(b, f"batch {i}") for i, b in enumerate(cases)]

# labels -> CE rows / targets (labelled prefix rows whose next token is not -100)
b = synthetic_batch(tok, seed=3)
lab = torch.where(b["moe_token_types"] | (b["attention_mask"] == 0), -100, b["input_ids"])
lab[:, 5] = -100
b["labels"] = lab
pb = pack_batch(b, tok, device="cpu")
tgt = lab.reshape(-1)[pb["idx_p"] + 1]
keep = (tgt != -100).nonzero().squeeze(1)
c.true("ce targets", torch.equal(pb["ce_targets"], tgt[keep]) and torch.equal(pb["ce_rows"], keep)
       and pb["ce_targets"].numel() > 0)

# static shapes: dummy prefix rows are appended, real rows are untouched, and batches of the same size have
# identical shapes (what a CUDA graph captures) -- with pad16 the prefix rows are ceil(n_p / 16) * 16 instead
static = [synthetic_batch(tok, seed=4), synthetic_batch(tok, seed=5)] + cases[3:]          # all micro-batch 4
T_bud = max(pack_batch(b, tok, device="cpu")["T_total"] for b in static + [synthetic_batch(tok, B=2)]) + 40
ROW_KEYS = ("idx_p", "pk_p", "pos_p")                                                     # tensors sized by the prefix rows
for pad16 in (False, True):
    shapes = None
    for i, b in enumerate(static + [synthetic_batch(tok, B=2, seed=8)]):
        p = pack_batch(b, tok, device="cpu")
        s = pack_batch_static(b, tok, T_bud, 512, device="cpu", pad16=pad16)
        n_p, n_a, T = p["idx_p"].numel(), p["idx_a"].numel(), p["T_total"]
        B = p["cu_all"].numel() - 1
        c.true(f"static budget {i} pad16={pad16}", s["T_total"] == T_bud == s["max_len"] and s["n_real"] == T
               and int(s["cu_all"][-1]) == T_bud and s["cu_all"][:B + 1].tolist() == p["cu_all"].tolist()
               and n_p <= s["idx_p"].numel() <= T_bud - n_a and s["idx_a"].numel() == n_a)
        pad = s["idx_p"].numel() - n_p
        c.true(f"static real rows kept {i} pad16={pad16}", torch.equal(s["idx_p"][:n_p], p["idx_p"]) and torch.equal(s["pk_p"][:n_p], p["pk_p"])
               and torch.equal(s["idx_a"], p["idx_a"]) and torch.equal(s["pk_a"], p["pk_a"]) and torch.equal(s["pos_a"], p["pos_a"])
               and bool((s["pos_p"][:, n_p:] == 0).all()) and bool((s["idx_p"][n_p:] == 0).all())
               and torch.equal(s["pk_p"][n_p:], torch.arange(T, T + pad)) and s["input_ids"].shape[1] == 512)
        c.true(f"static pad16 {i} pad16={pad16}", (s["idx_p"].numel() % 16 == 0) if pad16 else (pad == T_bud - T),
               f"{n_p} real + {pad} dummy prefix rows, slack {T_bud - T}")
        extra = s["cu_all"][B + 1:].tolist()
        c.true(f"static dummies trail {i} pad16={pad16}", all(x >= T for x in extra),      # no dummy row precedes a real one
               f"document boundaries after the real ones: {extra} (real tokens end at {T})")
        cur = {k: tuple(v.shape) for k, v in s.items() if torch.is_tensor(v)}
        if i == len(static):                                           # the micro-batch-2 batch: budget checks only
            continue
        if shapes is None:
            shapes = cur
        else:
            fixed = [k for k in cur if k not in ROW_KEYS + ("cu_all",)]
            ok = (all(cur[k] == shapes[k] for k in fixed)
                  and all(cur[k][0] == s["idx_p"].numel() for k in ("idx_p", "pk_p"))
                  and cur["pos_p"][1] == s["idx_p"].numel()
                  and abs(cur["cu_all"][0] - shapes["cu_all"][0]) <= 1
                  and (pad16 or cur == shapes))
            diff = {k: (cur[k], shapes[k]) for k in cur if cur[k] != shapes[k]}
            c.true(f"static shapes constant {i} pad16={pad16}", ok,
                   f"{len(cur)} tensors, {len(fixed)} fixed" + ("" if ok else f"; differ from batch 0: {diff}"))

# ----------------------------------------------------------------------------------------------
# 4. stretch_batch: mixed-length prompt emulation
# ----------------------------------------------------------------------------------------------
special = (tok["image"], tok["vision_start"], tok["vision_end"], tok["propri"])
for b in (synthetic_batch(tok, seed=6), synthetic_batch(tok, B=3, seed=7)) + tuple(cases[3:]):
    am = b["attention_mask"]
    n_act = int(b["moe_token_types"].sum())
    for factors in ((1, 2), (1, 4), (1, 1, 1, 2)):
        sb = stretch_batch(b, factors)
        c.true(f"stretch actions {factors}", int(sb["moe_token_types"].sum()) == n_act
               and torch.equal(sb["moe_token_types"][sb["moe_token_types"].bool()], b["moe_token_types"][b["moe_token_types"].bool()]))
        c.true(f"stretch non-text {factors}", all(torch.equal(sb[k], b[k]) for k in ("action_chunk", "dof_mask", "pixel_values", "proprioception")),
               "images / actions / state untouched")
        ok = True
        for i in range(am.shape[0]):                                   # sample i: its language tokens are repeated factors[i]-1 times
            n = int(am[i].sum())
            lang = int((~b["moe_token_types"][i, :n] & ~torch.isin(b["input_ids"][i, :n], torch.tensor(special))).sum())
            extra = lang * (factors[i % len(factors)] - 1)
            ok &= int(sb["attention_mask"][i].sum()) == n + extra
            ok &= (int(sb["input_ids"][i, 0]) == int(b["input_ids"][i, 0]) and bool((sb["input_ids"][i, 1:1 + extra] == 220).all())
                   and torch.equal(sb["input_ids"][i, 1 + extra:n + extra], b["input_ids"][i, 1:n]))   # inserted right after the first token
        c.true(f"stretch lengths {factors}", ok, "every sample = its original sequence + language tokens x (factor - 1)")
        c.true(f"stretch padding {factors}", padding_stats(sb)["pad_fraction"] > 0 and padding_stats(b)["pad_fraction"] >= 0
               and pack_batch(sb, tok, device="cpu")["idx_a"].numel() == pack_batch(b, tok, device="cpu")["idx_a"].numel())

sys.exit(c.report())
