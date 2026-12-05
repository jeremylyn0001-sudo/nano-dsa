"""JIT-compiled CUDA C++ ops (fast_topk + fused_rmsnorm) with seamless PyTorch fallback."""

import os
import torch

_EXT = None
_TRIED = False


def _load_ext():
    global _EXT, _TRIED
    if _TRIED:
        return _EXT
    _TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load
        src = os.path.join(os.path.dirname(__file__), "csrc", "dsa_ops.cu")
        _EXT = load(
            name="nano_dsa_cuda_ops",
            sources=[src],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception:
        _EXT = None
    return _EXT


def has_cuda_ops() -> bool:
    return _load_ext() is not None


def fast_topk(scores: torch.Tensor, k: int, use_cuda_ext: bool = True) -> torch.Tensor:
    """Return [B, k] int32 indices of exact Top-K elements per row (unordered set)."""
    k_eff = min(k, scores.shape[-1])
    ext = _load_ext() if (use_cuda_ext and scores.is_cuda and scores.dtype == torch.float32) else None
    if ext is not None and 1024 <= scores.shape[-1] <= 32768:
        return ext.fast_topk(scores, k_eff)
    return scores.topk(k_eff, dim=-1).indices.to(torch.int32)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, use_cuda_ext: bool = True) -> torch.Tensor:
    """128-bit vectorized fused RMSNorm (BF16/FP16 on CUDA, PyTorch fallback otherwise)."""
    ext = (
        _load_ext()
        if (use_cuda_ext and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.shape[-1] % 8 == 0)
        else None
    )
    if ext is not None:
        return ext.fused_rmsnorm(x, weight, eps)
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
