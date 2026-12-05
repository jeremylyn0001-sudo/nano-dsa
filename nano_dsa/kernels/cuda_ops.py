"""JIT-compiled CUDA C++ ops with seamless PyTorch fallbacks:
fast_topk | fused_rmsnorm | fused_rope | fp8_gemv | fp8_absorb_q | fp8_absorb_o
"""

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
        _EXT = load(name="nano_dsa_cuda_ops", sources=[src], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
    except Exception:
        _EXT = None
    return _EXT


def has_cuda_ops() -> bool:
    return _load_ext() is not None


def fast_topk(scores: torch.Tensor, k: int, use_cuda_ext: bool = True) -> torch.Tensor:
    k_eff = min(k, scores.shape[-1])
    ext = _load_ext() if (use_cuda_ext and scores.is_cuda and scores.dtype == torch.float32) else None
    if ext is not None and 1024 <= scores.shape[-1] <= 32768:
        return ext.fast_topk(scores, k_eff)
    return scores.topk(k_eff, dim=-1).indices.to(torch.int32)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, use_cuda_ext: bool = True) -> torch.Tensor:
    ext = _load_ext() if (use_cuda_ext and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.shape[-1] % 8 == 0) else None
    if ext is not None:
        return ext.fused_rmsnorm(x, weight, eps)
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, use_cuda_ext: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    ext = _load_ext() if (use_cuda_ext and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.shape[-1] % 8 == 0) else None
    if ext is not None:
        return ext.fused_add_rmsnorm(x, residual, weight, eps)
    h = x + residual
    return fused_rmsnorm(h, weight, eps, use_cuda_ext=False), h


def fused_swiglu(gate_up: torch.Tensor, use_cuda_ext: bool = True) -> torch.Tensor:
    ext = _load_ext() if (use_cuda_ext and gate_up.is_cuda and gate_up.dtype in (torch.bfloat16, torch.float16) and gate_up.shape[-1] % 16 == 0) else None
    if ext is not None:
        return ext.fused_swiglu(gate_up)
    g, u = gate_up.chunk(2, dim=-1)
    return (torch.nn.functional.silu(g.float()) * u.float()).to(gate_up.dtype)


def fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor, interleaved: bool = True, use_cuda_ext: bool = True) -> torch.Tensor:
    ext = _load_ext() if (use_cuda_ext and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.ndim in (2, 3)) else None
    if ext is not None:
        return ext.fused_rope(x, cos, sin, positions, interleaved)
    c, s = cos[positions].to(x.dtype), sin[positions].to(x.dtype)
    while c.ndim < x.ndim:
        c, s = c.unsqueeze(1), s.unsqueeze(1)
    if interleaved:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def fp8_gemv_cuda_opt(x2d: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor | None:
    ext = _load_ext() if (x2d.is_cuda and 1 <= x2d.shape[0] <= 8 and x2d.dtype in (torch.bfloat16, torch.float16) and x2d.shape[1] % 16 == 0) else None
    return ext.fp8_gemv(x2d, w_fp8, w_scale) if ext is not None else None


def fp8_absorb_q(q_nope: torch.Tensor, kv_b_fp8: torch.Tensor, kv_b_scale: torch.Tensor) -> torch.Tensor:
    ext = _load_ext()
    assert ext is not None
    return ext.fp8_absorb_q(q_nope, kv_b_fp8, kv_b_scale)


def fp8_absorb_o(o_lat: torch.Tensor, kv_b_fp8: torch.Tensor, kv_b_scale: torch.Tensor) -> torch.Tensor:
    ext = _load_ext()
    assert ext is not None
    return ext.fp8_absorb_o(o_lat, kv_b_fp8, kv_b_scale)
