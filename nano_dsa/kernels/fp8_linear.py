"""Triton block-wise (128x128) FP8 weight-only (W8A16) Linear kernels for DeepSeek-V3.2.

Reads native `float8_e4m3fn` weights directly from HBM (2x lower weight bandwidth & VRAM)
and dequantizes on-the-fly in registers using per-128x128 block `weight_scale_inv`.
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
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _fp8_block_gemv_kernel(
        x_ptr, w_ptr, s_ptr, out_ptr,
        N, K,
        stride_wn, stride_sn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """M == 1 coalesced FP8 GEMV: BLOCK_N divides 128, BLOCK_K == 128 -> 1 scalar scale per tile."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        n_blk = (pid_n * BLOCK_N) // 128
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        num_k_blks = tl.cdiv(K, BLOCK_K)
        for kb in range(0, num_k_blks):
            k_idx = kb * BLOCK_K + offs_k
            k_mask = k_idx < K
            x = tl.load(x_ptr + k_idx, mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :],
                mask=n_mask[:, None] & k_mask[None, :], other=0.0,
            ).to(tl.float32)
            s = tl.load(s_ptr + n_blk * stride_sn + kb).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1) * s

        tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _fp8_block_gemm_kernel(
        x_ptr, w_ptr, s_ptr, out_ptr,
        M, N, K,
        stride_xm, stride_wn, stride_sn, stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """M > 1 Tensor-Core W8A16 FP8 GEMM: dequantizes w_fp8 to x.dtype in registers before tl.dot."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        n_blk = (pid_n * BLOCK_N) // 128
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_k_blks = tl.cdiv(K, BLOCK_K)
        for kb in range(0, num_k_blks):
            k_idx = kb * BLOCK_K + offs_k
            k_mask = k_idx < K
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0,
            )
            w_fp8 = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :],
                mask=n_mask[:, None] & k_mask[None, :], other=0.0,
            )
            s = tl.load(s_ptr + n_blk * stride_sn + kb).to(tl.float32)
            w = w_fp8.to(x.dtype)
            acc += tl.dot(x, tl.trans(w)).to(tl.float32) * s

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def fp8_block_linear(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, use_cuda_gemv: bool = True) -> torch.Tensor:
    """Compute x @ dequant(w_fp8, w_scale)^T with on-the-fly 128x128 block dequantization."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    m, k = x2d.shape
    n = w_fp8.shape[0]

    if use_cuda_gemv and m == 1:
        y_cu = fp8_gemv_cuda_opt(x2d, w_fp8, w_scale)
        if y_cu is not None:
            return y_cu.view(*orig_shape[:-1], n)

    out = torch.empty((m, n), device=x.device, dtype=x.dtype)

    if HAS_TRITON and x.is_cuda:
        if m == 1:
            block_n = 16
            _fp8_block_gemv_kernel[(triton.cdiv(n, block_n),)](
                x2d, w_fp8, w_scale, out,
                n, k, w_fp8.stride(0), w_scale.stride(0),
                BLOCK_N=block_n, BLOCK_K=128,
                num_warps=4, num_stages=3,
            )
        else:
            block_m = 16 if m <= 16 else 32
            block_n = 64
            grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
            _fp8_block_gemm_kernel[grid](
                x2d, w_fp8, w_scale, out,
                m, n, k, x2d.stride(0), w_fp8.stride(0), w_scale.stride(0), out.stride(0),
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128,
                num_warps=4, num_stages=3,
            )
        return out.view(*orig_shape[:-1], n)

    # Fallback reference
    s = w_scale.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n, :k]
    w_deq = (w_fp8.float() * s).to(x.dtype)
    return F.linear(x2d, w_deq).view(*orig_shape[:-1], n)


class FP8BlockLinear(nn.Module):
    """Drop-in replacement for nn.Linear storing 128x128 block-quantized FP8 weights."""

    def __init__(self, w_fp8: torch.Tensor, w_scale: torch.Tensor):
        super().__init__()
        self.register_buffer("weight_fp8", w_fp8.contiguous())
        self.register_buffer("weight_scale_inv", w_scale.float().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_block_linear(x, self.weight_fp8, self.weight_scale_inv)
