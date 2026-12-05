"""Block-wise (128x128) FP8 weight-only (W8A16) Linear for DeepSeek-V3.2.

- M == 1 (Decode GEMV): CUDA C++ 128-bit coalesced `fp8_gemv` (955-965 GB/s = 95.7% peak)
- M >  1 (Batch/Prefill): Triton Tensor-Core `_fp8_gemm_kernel`
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cuda_ops import fp8_gemv_cuda_opt

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = tl = None
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _fp8_gemm_kernel(
        x_ptr, w_ptr, s_ptr, out_ptr, M, N, K, sx_m, sw_n, ss_n, so_m,
        PER_ROW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pm, pn = tl.program_id(0), tl.program_id(1)
        om, on, ok = pm * BM + tl.arange(0, BM), pn * BN + tl.arange(0, BN), tl.arange(0, BK)
        mm, nm = om < M, on < N
        n_blk = (pn * BN) // 128
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(0, tl.cdiv(K, BK)):
            ki = kb * BK + ok
            km = ki < K
            x = tl.load(x_ptr + om[:, None] * sx_m + ki[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            w = tl.load(w_ptr + on[:, None] * sw_n + ki[None, :], mask=nm[:, None] & km[None, :], other=0.0).to(x.dtype)
            if PER_ROW:
                s = tl.load(s_ptr + on * ss_n + kb, mask=nm, other=1.0).to(tl.float32)[None, :]
            else:
                s = tl.load(s_ptr + n_blk * ss_n + kb).to(tl.float32)
            acc += tl.dot(x, tl.trans(w)).to(tl.float32) * s
        tl.store(out_ptr + om[:, None] * so_m + on[None, :], acc.to(out_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


def fp8_block_linear(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Compute x @ dequant(w_fp8, w_scale)^T with on-the-fly 128x128 (or 1x128 per-row) block dequantization."""
    orig = x.shape
    x2d = x.reshape(-1, orig[-1]).contiguous()
    m, k = x2d.shape
    n = w_fp8.shape[0]
    if 1 <= m <= 8 and (y := fp8_gemv_cuda_opt(x2d, w_fp8, w_scale)) is not None:
        return y.view(*orig[:-1], n)
    per_row = w_scale.shape[0] == n
    if HAS_TRITON and x.is_cuda:
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        bm = 16 if m <= 16 else 32
        _fp8_gemm_kernel[(triton.cdiv(m, bm), triton.cdiv(n, 64))](
            x2d, w_fp8, w_scale, out, m, n, k, x2d.stride(0), w_fp8.stride(0), w_scale.stride(0), out.stride(0),
            PER_ROW=per_row, BM=bm, BN=64, BK=128, num_warps=4, num_stages=3,
        )
        return out.view(*orig[:-1], n)
    s = w_scale.float().repeat_interleave(1 if per_row else 128, 0).repeat_interleave(128, 1)[:n, :k]
    return F.linear(x2d, (w_fp8.float() * s).to(x.dtype)).view(*orig[:-1], n)


class FP8BlockLinear(nn.Module):
    """Drop-in nn.Linear storing native 128x128 block-quantized FP8 weights."""

    def __init__(self, w_fp8: torch.Tensor, w_scale: torch.Tensor):
        super().__init__()
        self.register_buffer("weight_fp8", w_fp8.contiguous())
        self.register_buffer("weight_scale_inv", w_scale.float().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_block_linear(x, self.weight_fp8, self.weight_scale_inv)
