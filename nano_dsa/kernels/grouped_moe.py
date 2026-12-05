"""Grouped local-expert SwiGLU GEMM (Triton fused kernel + PyTorch fallback)."""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def _align_blocks(expert_counts: torch.Tensor, block_m: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build block-aligned padded token map for sorted tokens belonging to local experts."""
    device = expert_counts.device
    counts = expert_counts.tolist()
    padded_ids, block_eids = [], []
    offset = 0
    for eid, cnt in enumerate(counts):
        if cnt == 0:
            continue
        n_blk = (cnt + block_m - 1) // block_m
        pad = n_blk * block_m - cnt
        padded_ids.append(torch.arange(offset, offset + cnt, device=device, dtype=torch.int32))
        if pad > 0:
            padded_ids.append(torch.full((pad,), -1, device=device, dtype=torch.int32))
        block_eids.extend([eid] * n_blk)
        offset += cnt
    if not padded_ids:
        return (
            torch.empty(0, device=device, dtype=torch.int32),
            torch.empty(0, device=device, dtype=torch.int32),
            0,
        )
    return (
        torch.cat(padded_ids),
        torch.tensor(block_eids, device=device, dtype=torch.int32),
        len(block_eids),
    )


if HAS_TRITON:
    @triton.jit
    def _grouped_gemm_kernel(
        x_ptr, w_ptr, out_ptr,
        tok_ids_ptr, blk_eids_ptr,
        N, K,
        stride_xm, stride_xk,
        stride_we, stride_wn, stride_wk,
        stride_om, stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        eid = tl.load(blk_eids_ptr + pid_m)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        tok = tl.load(tok_ids_ptr + offs_m)
        m_mask = tok >= 0
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_base = w_ptr + eid * stride_we
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x = tl.load(
                x_ptr + tl.where(m_mask, tok, 0)[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :], other=0.0,
            )
            w = tl.load(
                w_base + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                mask=n_mask[None, :] & k_mask[:, None], other=0.0,
            )
            acc += tl.dot(x, w).to(tl.float32)

        tl.store(
            out_ptr + tl.where(m_mask, tok, 0)[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def grouped_swiglu_moe(
    x_sorted: torch.Tensor,
    expert_counts: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute SwiGLU FFN over tokens already sorted by local expert id.

    Args:
        x_sorted: [M, D]
        expert_counts: [E_local] int64 counts summing to M
        w_gate_up: [E_local, 2 * I, D]
        w_down: [E_local, D, I]
    """
    m, d = x_sorted.shape
    if m == 0:
        return torch.empty_like(x_sorted)
    inter_dim = w_down.shape[-1]

    if use_triton and HAS_TRITON and x_sorted.is_cuda and m >= 16:
        block_m, block_n, block_k = 32, 64, 32
        tok_ids, blk_eids, n_blocks = _align_blocks(expert_counts, block_m)
        if n_blocks == 0:
            return torch.empty_like(x_sorted)
        gate_up = torch.empty((m, 2 * inter_dim), device=x_sorted.device, dtype=x_sorted.dtype)
        _grouped_gemm_kernel[(n_blocks, triton.cdiv(2 * inter_dim, block_n))](
            x_sorted.contiguous(), w_gate_up.contiguous(), gate_up,
            tok_ids, blk_eids, 2 * inter_dim, d,
            x_sorted.stride(0), x_sorted.stride(1),
            w_gate_up.stride(0), w_gate_up.stride(1), w_gate_up.stride(2),
            gate_up.stride(0), gate_up.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        )
        g, u = gate_up.chunk(2, dim=-1)
        act = (F.silu(g.float()) * u.float()).to(x_sorted.dtype).contiguous()
        out = torch.empty((m, d), device=x_sorted.device, dtype=x_sorted.dtype)
        _grouped_gemm_kernel[(n_blocks, triton.cdiv(d, block_n))](
            act, w_down.contiguous(), out,
            tok_ids, blk_eids, d, inter_dim,
            act.stride(0), act.stride(1),
            w_down.stride(0), w_down.stride(1), w_down.stride(2),
            out.stride(0), out.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        )
        return out

    # PyTorch grouped fallback (exact FP16/FP32 reference)
    out = torch.empty_like(x_sorted)
    offset = 0
    for eid, cnt in enumerate(expert_counts.tolist()):
        if cnt == 0:
            continue
        xi = x_sorted[offset : offset + cnt]
        gu = F.linear(xi, w_gate_up[eid])
        g, u = gu.chunk(2, dim=-1)
        act = (F.silu(g.float()) * u.float()).to(x_sorted.dtype)
        out[offset : offset + cnt] = F.linear(act, w_down[eid])
        offset += cnt
    return out
