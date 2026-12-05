"""Triton kernels (with PyTorch fallbacks) for DeepSeek-V3.2 DSA (BF16/FP16 & FP8 KV):
1. store_three_stream_kv:     fused paged write of (kv_latent, k_rope, index_k) + optional FP8 quant
2. dsa_indexer_score_paged:   paged Lightning Indexer decode scoring
3. dsa_indexer_prefill_paged: paged causal Lightning Indexer prefill/MTP scoring (upper-tri skip)
4. dsa_sparse_decode:         Top-K sparse paged Dynamic Split-K Flash-Decoding (also drives prefill/MTP)
"""

import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = tl = None
    HAS_TRITON = False

_WORKSPACE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_workspace(device: torch.device, bsz: int, h: int, splits: int, d_c: int, dtype: torch.dtype, reuse: bool):
    if (not reuse) or (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        return (
            torch.empty((bsz, h, splits, d_c), device=device, dtype=dtype),
            torch.empty((bsz, h, splits), device=device, dtype=torch.float32),
        )
    key = (device, bsz, h, splits, d_c, dtype)
    if key not in _WORKSPACE:
        _WORKSPACE[key] = (
            torch.empty((bsz, h, splits, d_c), device=device, dtype=dtype),
            torch.empty((bsz, h, splits), device=device, dtype=torch.float32),
        )
    return _WORKSPACE[key]


def compute_num_kv_splits(
    batch_size: int,
    num_heads: int,
    active_k: int,
    device: torch.device,
    block_h: int = 16,
    block_n: int = 16,
    max_splits: int = 64,
    sm_multiplier: float = 1.0,
) -> int:
    """SM-aware dynamic Split-K heuristic targeting `sm_multiplier * num_sms` active blocks."""
    if active_k <= block_n:
        return 1
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 16
    base = max(1, batch_size * max(1, math.ceil(num_heads / block_h)))
    target = max(1, math.ceil((sm_multiplier * num_sms) / base))
    return max(1, min(target, max(1, math.ceil(active_k / block_n)), max_splits))


if HAS_TRITON:
    @triton.jit
    def _store_kv_kernel(
        kvl, kr, ik, pkvl, pkr, pik, pkvl_s, pik_s, slot_ptr,
        s_kvl, s_kr, s_ik, sp_kvl_b, sp_kvl_s, sp_kr_b, sp_kr_s, sp_ik_b, sp_ik_s,
        sp_kvl_sb, sp_ik_sb,
        HAS_IDX: tl.constexpr, FP8_KV: tl.constexpr, PAGE: tl.constexpr, D_C: tl.constexpr, D_R: tl.constexpr, D_I: tl.constexpr,
    ):
        pid = tl.program_id(0)
        slot = tl.load(slot_ptr + pid)
        if slot < 0:
            return
        b, o = slot // PAGE, slot % PAGE
        oc = tl.arange(0, D_C)
        v_kv = tl.load(kvl + pid * s_kvl + oc)
        if FP8_KV:
            vf = v_kv.to(tl.float32)
            sc = tl.maximum(tl.max(tl.abs(vf), axis=0), 1e-6) / 448.0
            tl.store(pkvl + b * sp_kvl_b + o * sp_kvl_s + oc, (vf / sc).to(tl.float8e4nv))
            tl.store(pkvl_s + b * sp_kvl_sb + o, sc)
        else:
            tl.store(pkvl + b * sp_kvl_b + o * sp_kvl_s + oc, v_kv)
        orr = tl.arange(0, D_R)
        tl.store(pkr + b * sp_kr_b + o * sp_kr_s + orr, tl.load(kr + pid * s_kr + orr))
        if HAS_IDX:
            oi = tl.arange(0, D_I)
            v_ik = tl.load(ik + pid * s_ik + oi)
            if FP8_KV:
                vf = v_ik.to(tl.float32)
                sc = tl.maximum(tl.max(tl.abs(vf), axis=0), 1e-6) / 448.0
                tl.store(pik + b * sp_ik_b + o * sp_ik_s + oi, (vf / sc).to(tl.float8e4nv))
                tl.store(pik_s + b * sp_ik_sb + o, sc)
            else:
                tl.store(pik + b * sp_ik_b + o * sp_ik_s + oi, v_ik)

    @triton.jit
    def _indexer_score_kernel(
        q_ptr, w_ptr, ik_pool, ik_scale, bt_ptr, slen_ptr, out_ptr,
        sq_b, sq_h, sw_b, sp_b, sp_s, sps_b, sbt_b, so_b,
        FP8_KV: tl.constexpr, H_I: tl.constexpr, BH: tl.constexpr, D_I: tl.constexpr, PAGE: tl.constexpr, BN: tl.constexpr,
    ):
        pid_b, pid_n = tl.program_id(0), tl.program_id(1)
        slen = tl.load(slen_ptr + pid_b)
        on = pid_n * BN + tl.arange(0, BN)
        n_m = on < slen
        oh, od = tl.arange(0, BH), tl.arange(0, D_I)
        h_m = oh < H_I

        q = tl.load(q_ptr + pid_b * sq_b + oh[:, None] * sq_h + od[None, :], mask=h_m[:, None], other=0.0)
        w = tl.load(w_ptr + pid_b * sw_b + oh, mask=h_m, other=0.0).to(tl.float32)
        sn = tl.where(n_m, on, 0)
        phys = tl.load(bt_ptr + pid_b * sbt_b + sn // PAGE, mask=n_m, other=0)
        off = sn % PAGE
        z_k = tl.zeros((), dtype=ik_pool.dtype.element_ty)
        k = tl.load(ik_pool + phys[:, None] * sp_b + off[:, None] * sp_s + od[None, :], mask=n_m[:, None], other=z_k)
        if FP8_KV:
            ks = tl.load(ik_scale + phys * sps_b + off, mask=n_m, other=1.0)
            dot = tl.dot(q, tl.trans(k.to(q.dtype))).to(tl.float32) * ks[None, :]
        else:
            dot = tl.dot(q, tl.trans(k)).to(tl.float32)
        sc = tl.sum(tl.maximum(dot, 0.0) * w[:, None], axis=0)
        tl.store(out_ptr + pid_b * so_b + on, tl.where(n_m, sc, float("-inf")), mask=n_m)

    @triton.jit
    def _indexer_prefill_kernel(
        q_ptr, w_ptr, ik_pool, ik_scale, bt_ptr, qpos_ptr, out_ptr, seq_len,
        sq_q, sq_h, sw_q, sp_b, sp_s, sps_b, so_q,
        FP8_KV: tl.constexpr, H_I: tl.constexpr, BH: tl.constexpr, D_I: tl.constexpr, PAGE: tl.constexpr, BN: tl.constexpr,
    ):
        pid_q, pid_n = tl.program_id(0), tl.program_id(1)
        pos_q = tl.load(qpos_ptr + pid_q)
        if pid_n * BN > pos_q:
            return
        on = pid_n * BN + tl.arange(0, BN)
        n_m = (on <= pos_q) & (on < seq_len)
        oh, od = tl.arange(0, BH), tl.arange(0, D_I)
        h_m = oh < H_I

        q = tl.load(q_ptr + pid_q * sq_q + oh[:, None] * sq_h + od[None, :], mask=h_m[:, None], other=0.0)
        w = tl.load(w_ptr + pid_q * sw_q + oh, mask=h_m, other=0.0).to(tl.float32)
        sn = tl.where(n_m, on, 0)
        phys = tl.load(bt_ptr + sn // PAGE, mask=n_m, other=0)
        off = sn % PAGE
        z_k = tl.zeros((), dtype=ik_pool.dtype.element_ty)
        k = tl.load(ik_pool + phys[:, None] * sp_b + off[:, None] * sp_s + od[None, :], mask=n_m[:, None], other=z_k)
        if FP8_KV:
            ks = tl.load(ik_scale + phys * sps_b + off, mask=n_m, other=1.0)
            dot = tl.dot(q, tl.trans(k.to(q.dtype))).to(tl.float32) * ks[None, :]
        else:
            dot = tl.dot(q, tl.trans(k)).to(tl.float32)
        sc = tl.sum(tl.maximum(dot, 0.0) * w[:, None], axis=0)
        tl.store(out_ptr + pid_q * so_q + on, tl.where(n_m, sc, float("-inf")), mask=on < seq_len)

    @triton.jit
    def _decode_stage1_kernel(
        qn_ptr, qr_ptr, kvl_pool, kvl_scale, kr_pool, bt_ptr, tk_ptr, slen_ptr, mo_ptr, ml_ptr, sm_scale,
        sqn_b, sqn_h, sqr_b, sqr_h, skvl_b, skvl_s, skvls_b, skr_b, skr_s, sbt_b, stk_b,
        smo_b, smo_h, smo_s, sml_b, sml_h, K_TOPK,
        FP8_KV: tl.constexpr, SPLITS: tl.constexpr, H: tl.constexpr, BH: tl.constexpr,
        D_C: tl.constexpr, D_R: tl.constexpr, PAGE: tl.constexpr, BN: tl.constexpr,
    ):
        pid_hg, pid_s, pid_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        slen = tl.load(slen_ptr + pid_b)
        act_k = tl.minimum(K_TOPK, slen)
        step = tl.cdiv(act_k, SPLITS)
        k_start, k_end = pid_s * step, tl.minimum((pid_s + 1) * step, act_k)

        oh = pid_hg * BH + tl.arange(0, BH)
        h_m = oh < H
        oc, orr = tl.arange(0, D_C), tl.arange(0, D_R)
        acc = tl.zeros((BH, D_C), dtype=tl.float32)
        m_i = tl.full((BH,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BH,), dtype=tl.float32)

        if k_start < k_end:
            qn = tl.load(qn_ptr + pid_b * sqn_b + oh[:, None] * sqn_h + oc[None, :], mask=h_m[:, None], other=0.0)
            qr = tl.load(qr_ptr + pid_b * sqr_b + oh[:, None] * sqr_h + orr[None, :], mask=h_m[:, None], other=0.0)
            z_kv = tl.zeros((), dtype=kvl_pool.dtype.element_ty)
            for k0 in range(k_start, k_end, BN):
                on = k0 + tl.arange(0, BN)
                in_r = on < k_end
                pos = tl.load(tk_ptr + pid_b * stk_b + on, mask=in_r, other=-1)
                val = in_r & (pos >= 0) & (pos < slen)
                sp = tl.where(val, pos, 0)
                phys = tl.load(bt_ptr + pid_b * sbt_b + sp // PAGE, mask=val, other=0)
                off = sp % PAGE
                kl_raw = tl.load(kvl_pool + phys[:, None] * skvl_b + off[:, None] * skvl_s + oc[None, :], mask=val[:, None], other=z_kv)
                kp = tl.load(kr_pool + phys[:, None] * skr_b + off[:, None] * skr_s + orr[None, :], mask=val[:, None], other=0.0)
                if FP8_KV:
                    kl = kl_raw.to(qn.dtype)
                    ks = tl.load(kvl_scale + phys * skvls_b + off, mask=val, other=1.0)
                    qk = (tl.dot(qn, tl.trans(kl)).to(tl.float32) * ks[None, :] + tl.dot(qr, tl.trans(kp)).to(tl.float32)) * sm_scale
                else:
                    kl = kl_raw
                    qk = (tl.dot(qn, tl.trans(kl)) + tl.dot(qr, tl.trans(kp))).to(tl.float32) * sm_scale
                qk = tl.where(val[None, :], qk, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.exp(tl.where(m_i > float("-inf"), m_i - m_new, float("-inf")))
                p = tl.exp(tl.where(val[None, :], qk - m_new[:, None], float("-inf")))
                if FP8_KV:
                    acc = acc * alpha[:, None] + tl.dot((p * ks[None, :]).to(qn.dtype), kl).to(tl.float32)
                else:
                    acc = acc * alpha[:, None] + tl.dot(p.to(kl.dtype), kl).to(tl.float32)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        tl.store(
            mo_ptr + pid_b * smo_b + oh[:, None] * smo_h + pid_s * smo_s + oc[None, :],
            (acc * inv_l[:, None]).to(mo_ptr.dtype.element_ty), mask=h_m[:, None],
        )
        tl.store(
            ml_ptr + pid_b * sml_b + oh * sml_h + pid_s,
            tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf")), mask=h_m,
        )

    @triton.jit
    def _decode_stage2_kernel(
        mo_ptr, ml_ptr, out_ptr, smo_b, smo_h, smo_s, sml_b, sml_h, so_b, so_h,
        SPLITS: tl.constexpr, D_C: tl.constexpr,
    ):
        pid_b, pid_h = tl.program_id(0), tl.program_id(1)
        oc = tl.arange(0, D_C)
        m_i, l_i = float("-inf"), 0.0
        acc = tl.zeros((D_C,), dtype=tl.float32)
        b_mo = pid_b * smo_b + pid_h * smo_h
        b_ml = pid_b * sml_b + pid_h * sml_h
        for s in range(0, SPLITS):
            lse = tl.load(ml_ptr + b_ml + s)
            v = tl.load(mo_ptr + b_mo + s * smo_s + oc).to(tl.float32)
            ok = lse > float("-inf")
            m_new = tl.where(ok, tl.maximum(m_i, lse), m_i)
            alpha = tl.exp(tl.where(m_i > float("-inf"), m_i - m_new, float("-inf")))
            w = tl.exp(tl.where(ok, lse - m_new, float("-inf")))
            acc = tl.where(ok, acc * alpha + v * w, acc)
            l_i = tl.where(ok, l_i * alpha + w, l_i)
            m_i = m_new
        tl.store(out_ptr + pid_b * so_b + pid_h * so_h + oc, tl.where(l_i > 0.0, acc / l_i, 0.0).to(out_ptr.dtype.element_ty))


def store_three_stream_kv(
    kv_latent, k_rope, index_k, kv_lat_pool, k_rope_pool, idx_k_pool, slot_mapping,
    kv_lat_scale=None, idx_k_scale=None,
) -> None:
    """Write [N, D] tensors into paged pools [num_blocks, block_size, D] (supports FP8 KV)."""
    n, page = kv_latent.shape[0], kv_lat_pool.shape[1]
    dc, dr = kv_latent.shape[-1], k_rope.shape[-1]
    fp8 = kv_lat_pool.dtype == torch.float8_e4m3fn
    if HAS_TRITON and kv_latent.is_cuda and (dc & (dc - 1) == 0) and (dr & (dr - 1) == 0):
        has_idx = index_k is not None and idx_k_pool is not None
        kvl, kr = kv_latent.contiguous(), k_rope.contiguous()
        ik = index_k.contiguous() if has_idx else kvl
        ikp = idx_k_pool if has_idx else kv_lat_pool
        kvs = kv_lat_scale if fp8 else kv_lat_pool
        iks = idx_k_scale if (fp8 and has_idx) else kvs
        _store_kv_kernel[(n,)](
            kvl, kr, ik, kv_lat_pool, k_rope_pool, ikp, kvs, iks, slot_mapping.contiguous(),
            kvl.stride(0), kr.stride(0), ik.stride(0),
            kv_lat_pool.stride(0), kv_lat_pool.stride(1), k_rope_pool.stride(0), k_rope_pool.stride(1),
            ikp.stride(0), ikp.stride(1), kvs.stride(0), iks.stride(0),
            HAS_IDX=has_idx, FP8_KV=fp8, PAGE=page, D_C=dc, D_R=dr, D_I=ik.shape[-1] if has_idx else 16,
        )
        return
    valid = slot_mapping >= 0
    if not valid.any():
        return
    slots = slot_mapping[valid].long()
    b, o = slots // page, slots % page
    if fp8:
        sc = kv_latent[valid].float().abs().amax(-1).clamp(min=1e-6) / 448.0
        kv_lat_pool[b, o] = (kv_latent[valid].float() / sc[:, None]).to(torch.float8_e4m3fn)
        kv_lat_scale[b, o] = sc
    else:
        kv_lat_pool[b, o] = kv_latent[valid]
    k_rope_pool[b, o] = k_rope[valid]
    if index_k is not None and idx_k_pool is not None:
        if fp8:
            sc = index_k[valid].float().abs().amax(-1).clamp(min=1e-6) / 448.0
            idx_k_pool[b, o] = (index_k[valid].float() / sc[:, None]).to(torch.float8_e4m3fn)
            idx_k_scale[b, o] = sc
        else:
            idx_k_pool[b, o] = index_k[valid]


def dsa_indexer_score_paged(q_idx, weights, idx_k_pool, block_table, seq_lens, max_seq_len: int, idx_k_scale=None) -> torch.Tensor:
    """Score decode queries [B, H_I, D_I] against paged index_k_pool -> [B, max_seq_len] fp32."""
    bsz, h_i, d_i = q_idx.shape
    page = idx_k_pool.shape[1]
    fp8 = idx_k_pool.dtype == torch.float8_e4m3fn
    out = torch.full((bsz, max_seq_len), float("-inf"), device=q_idx.device, dtype=torch.float32)
    if HAS_TRITON and q_idx.is_cuda and (d_i & (d_i - 1) == 0) and d_i >= 16:
        bh = max(16, 1 << (h_i - 1).bit_length())
        q_c, w_c, bt_c, sl_c = q_idx.contiguous(), weights.contiguous(), block_table.contiguous(), seq_lens.contiguous()
        iks = idx_k_scale if fp8 else idx_k_pool
        _indexer_score_kernel[(bsz, triton.cdiv(max_seq_len, 32))](
            q_c, w_c, idx_k_pool, iks, bt_c, sl_c, out,
            q_c.stride(0), q_c.stride(1), w_c.stride(0), idx_k_pool.stride(0), idx_k_pool.stride(1),
            iks.stride(0), bt_c.stride(0), out.stride(0),
            FP8_KV=fp8, H_I=h_i, BH=bh, D_I=d_i, PAGE=page, BN=32,
        )
        return out
    pos = torch.arange(max_seq_len, device=q_idx.device)[None, :].expand(bsz, -1)
    safe = pos.clamp(max=max(max_seq_len - 1, 0))
    phys = block_table.gather(1, (safe // page).long())
    k_all = idx_k_pool[phys, (safe % page).long()].float()
    if fp8:
        k_all = k_all * idx_k_scale[phys, (safe % page).long()].unsqueeze(-1)
    scores = (F.relu(torch.einsum("bhd,bld->bhl", q_idx.float(), k_all)) * weights.float().unsqueeze(-1)).sum(1)
    return scores.masked_fill(~(pos < seq_lens[:, None]), float("-inf"))


def dsa_indexer_prefill_paged(
    q_idx: torch.Tensor,
    weights: torch.Tensor,
    idx_k_pool: torch.Tensor,
    block_table_1d: torch.Tensor,
    q_positions: torch.Tensor,
    seq_len: int,
    idx_k_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal paged Lightning Indexer for Q query tokens [Q, H_I, D_I] at `q_positions` -> [Q, seq_len] fp32."""
    q_len, h_i, d_i = q_idx.shape
    page = idx_k_pool.shape[1]
    fp8 = idx_k_pool.dtype == torch.float8_e4m3fn
    out = torch.full((q_len, seq_len), float("-inf"), device=q_idx.device, dtype=torch.float32)
    if HAS_TRITON and q_idx.is_cuda and (d_i & (d_i - 1) == 0) and d_i >= 16:
        bh = max(16, 1 << (h_i - 1).bit_length())
        q_c, w_c = q_idx.contiguous(), weights.contiguous()
        iks = idx_k_scale if fp8 else idx_k_pool
        _indexer_prefill_kernel[(q_len, triton.cdiv(seq_len, 32))](
            q_c, w_c, idx_k_pool, iks,
            block_table_1d.contiguous(), q_positions.to(torch.int32).contiguous(), out, seq_len,
            q_c.stride(0), q_c.stride(1), w_c.stride(0), idx_k_pool.stride(0), idx_k_pool.stride(1),
            iks.stride(0), out.stride(0),
            FP8_KV=fp8, H_I=h_i, BH=bh, D_I=d_i, PAGE=page, BN=32,
        )
        return out
    pos_k = torch.arange(seq_len, device=q_idx.device)
    phys = block_table_1d[(pos_k // page).long()]
    k_all = idx_k_pool[phys, (pos_k % page).long()].float()
    if fp8:
        k_all = k_all * idx_k_scale[phys, (pos_k % page).long()].unsqueeze(-1)
    scores = (F.relu(torch.einsum("qhd,sd->qhs", q_idx.float(), k_all)) * weights.float().unsqueeze(-1)).sum(1)
    return scores.masked_fill(pos_k[None, :] > q_positions[:, None], float("-inf"))


def dsa_sparse_decode(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_lat_pool: torch.Tensor,
    k_rope_pool: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    num_splits: int | None = None,
    use_triton: bool = True,
    block_h: int = 16,
    block_n: int = 16,
    num_stages: int = 3,
    reuse_workspace: bool = True,
    mid_dtype: torch.dtype | None = None,
    kv_lat_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse Top-K paged MLA attention returning latent output [B, H, D_c] (supports Decode, Prefill & FP8 KV)."""
    bsz, h, d_c = q_nope.shape
    d_r, k_topk, page = q_rope.shape[-1], topk_indices.shape[-1], kv_lat_pool.shape[1]
    fp8 = kv_lat_pool.dtype == torch.float8_e4m3fn

    if use_triton and HAS_TRITON and q_nope.is_cuda and (d_c & (d_c - 1) == 0) and (d_r & (d_r - 1) == 0) and d_c >= 16:
        nw = 8 if block_h >= 64 else 4
        ns = min(num_stages, 2) if (block_h >= 64 or block_n >= 32) else num_stages
        splits = compute_num_kv_splits(bsz, h, k_topk, q_nope.device, block_h, block_n) if num_splits is None else max(1, num_splits)
        mid_out, mid_lse = _get_workspace(q_nope.device, bsz, h, splits, d_c, mid_dtype or q_nope.dtype, reuse_workspace)
        qn_c, qr_c, tk_c, sl_c = q_nope.contiguous(), q_rope.contiguous(), topk_indices.contiguous(), seq_lens.contiguous()
        bt = block_table if block_table.stride(1) == 1 else block_table.contiguous()
        kvs = kv_lat_scale if fp8 else kv_lat_pool
        _decode_stage1_kernel[(triton.cdiv(h, block_h), splits, bsz)](
            qn_c, qr_c, kv_lat_pool, kvs, k_rope_pool,
            bt, tk_c, sl_c, mid_out, mid_lse, sm_scale,
            qn_c.stride(0), qn_c.stride(1), qr_c.stride(0), qr_c.stride(1),
            kv_lat_pool.stride(0), kv_lat_pool.stride(1), kvs.stride(0), k_rope_pool.stride(0), k_rope_pool.stride(1),
            bt.stride(0), tk_c.stride(0),
            mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_lse.stride(0), mid_lse.stride(1),
            k_topk, FP8_KV=fp8, SPLITS=splits, H=h, BH=block_h, D_C=d_c, D_R=d_r, PAGE=page, BN=block_n,
            num_warps=nw, num_stages=ns,
        )
        if splits == 1:
            return mid_out[:, :, 0, :].to(q_nope.dtype)
        out = torch.empty((bsz, h, d_c), device=q_nope.device, dtype=q_nope.dtype)
        _decode_stage2_kernel[(bsz, h)](
            mid_out, mid_lse, out,
            mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_lse.stride(0), mid_lse.stride(1),
            out.stride(0), out.stride(1), SPLITS=splits, D_C=d_c,
        )
        return out

    # Exact PyTorch reference
    valid = (topk_indices >= 0) & (topk_indices < seq_lens[:, None])
    safe = topk_indices.clamp(min=0).long()
    phys = block_table.gather(1, safe // page)
    k_lat = kv_lat_pool[phys, safe % page].float()
    if fp8:
        k_lat = k_lat * kv_lat_scale[phys, safe % page].unsqueeze(-1)
    k_pe = k_rope_pool[phys, safe % page].float()
    scores = (
        torch.einsum("bhc,bkc->bhk", q_nope.float(), k_lat)
        + torch.einsum("bhr,bkr->bhk", q_rope.float(), k_pe)
    ) * sm_scale
    probs = torch.nan_to_num(torch.softmax(scores.masked_fill(~valid[:, None, :], float("-inf")), dim=-1), nan=0.0)
    return torch.einsum("bhk,bkc->bhc", probs, k_lat).to(q_nope.dtype)
