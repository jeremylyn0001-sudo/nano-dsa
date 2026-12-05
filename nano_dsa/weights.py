"""Minimal partial-shard loader + block-FP8 quantizer for DeepSeek-V3.2 safetensors weights."""

import json
import os
import torch
import torch.nn.functional as F

from .kernels.fp8_linear import FP8BlockLinear
from .model import DeepSeekDSAModel, DenseMLP


def dequant_fp8_block(w: torch.Tensor, scale: torch.Tensor, block: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    n, k = w.shape
    rb = 1 if scale.shape[0] == n else block
    s = scale.float().repeat_interleave(rb, dim=0).repeat_interleave(block, dim=1)[:n, :k]
    return (w.float() * s).to(dtype)


def quantize_fp8_block(w: torch.Tensor, block: int = 128, per_row: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight [N, K] into FP8 E4M3 with 128x128 or 1x128 (per-row) block scales."""
    n, k = w.shape
    rb = 1 if per_row else block
    pn, pk = (rb - n % rb) % rb, (block - k % block) % block
    wp = F.pad(w.float(), (0, pk, 0, pn)) if (pn or pk) else w.float()
    nb, kb = wp.shape[0] // rb, wp.shape[1] // block
    blk = wp.view(nb, rb, kb, block)
    scale = blk.abs().amax(dim=(1, 3)).clamp(min=1e-6) / 448.0
    q = (blk / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(nb * rb, kb * block)[:n, :k]
    return q.contiguous(), scale.contiguous()


def quantize_lm_head_fp8(model: DeepSeekDSAModel) -> None:
    """Convert `model.lm_head` to 1x128 per-row block-FP8 (`FP8BlockLinear`, -48% VRAM & ~2x decode GEMV)."""
    if isinstance(model.lm_head, FP8BlockLinear):
        return
    q, s = quantize_fp8_block(model.lm_head.weight.detach(), per_row=True)
    model.lm_head = FP8BlockLinear(q.to(model.lm_head.weight.device), s.to(model.lm_head.weight.device))


def load_deepseek_v32_layers(
    model: DeepSeekDSAModel,
    ckpt_dir: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    keep_fp8: bool = False,
    fp8_lm_head: bool = False,
) -> None:
    """Load real DeepSeek-V3.2 weights for layers 0..num_layers-1 directly into `model`.

    Set `keep_fp8=True` to retain native 128x128 FP8 weights (`FP8BlockLinear`) for W8A16 decode.
    Set `fp8_lm_head=True` to also quantize `lm_head` to 128x128 block-FP8.
    """
    from safetensors import safe_open

    wm = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    prefixes = ("model.embed_tokens",) + tuple(f"model.layers.{i}." for i in range(model.cfg.num_layers))
    head_shards = {wm[k] for k in ("model.norm.weight", "lm_head.weight") if k in wm}
    has_head = bool(head_shards) and all(os.path.exists(os.path.join(ckpt_dir, s)) for s in head_shards)
    if has_head:
        prefixes += ("model.norm", "lm_head")

    shards = sorted({v for k, v in wm.items() if k.startswith(prefixes)})
    handles = {s: safe_open(os.path.join(ckpt_dir, s), framework="pt", device="cpu") for s in shards}

    def get(name: str) -> torch.Tensor:
        w = handles[wm[name]].get_tensor(name)
        sc = f"{name}_scale_inv"
        return dequant_fp8_block(w, handles[wm[sc]].get_tensor(sc), dtype=dtype) if sc in wm else w.to(dtype)

    def load_lin(parent: torch.nn.Module, attr: str, name: str) -> None:
        sc = f"{name}_scale_inv"
        if keep_fp8 and sc in wm:
            setattr(parent, attr, FP8BlockLinear(handles[wm[name]].get_tensor(name).to(device), handles[wm[sc]].get_tensor(sc).to(device)))
        else:
            getattr(parent, attr).weight.copy_(get(name).to(device))

    with torch.no_grad():
        model.embed.weight.copy_(get("model.embed_tokens.weight").to(device))
        if has_head:
            model.norm.weight.copy_(get("model.norm.weight").to(device))
            model.lm_head.weight.copy_(get("lm_head.weight").to(device))
        if fp8_lm_head:
            quantize_lm_head_fp8(model)

        for i, lyr in enumerate(model.layers):
            p = f"model.layers.{i}"
            lyr.attn_norm.weight.copy_(get(f"{p}.input_layernorm.weight").to(device))
            lyr.ffn_norm.weight.copy_(get(f"{p}.post_attention_layernorm.weight").to(device))

            a = lyr.attn
            load_lin(a, "q_a_proj", f"{p}.self_attn.q_a_proj.weight")
            a.q_a_norm.weight.copy_(get(f"{p}.self_attn.q_a_layernorm.weight").to(device))
            load_lin(a, "q_b_proj", f"{p}.self_attn.q_b_proj.weight")
            load_lin(a, "kv_a_proj", f"{p}.self_attn.kv_a_proj_with_mqa.weight")
            a.kv_a_norm.weight.copy_(get(f"{p}.self_attn.kv_a_layernorm.weight").to(device))
            load_lin(a, "kv_b_proj", f"{p}.self_attn.kv_b_proj.weight")
            load_lin(a, "o_proj", f"{p}.self_attn.o_proj.weight")

            load_lin(a.indexer, "wq", f"{p}.self_attn.indexer.wq_b.weight")
            load_lin(a.indexer, "wk", f"{p}.self_attn.indexer.wk.weight")
            a.indexer.k_norm.weight.copy_(get(f"{p}.self_attn.indexer.k_norm.weight").to(device))
            a.indexer.k_norm.bias.copy_(get(f"{p}.self_attn.indexer.k_norm.bias").to(device))
            a.indexer.weights_proj.weight.copy_(get(f"{p}.self_attn.indexer.weights_proj.weight").to(device))
            a.prepare_fast_weights()

            if isinstance(lyr.moe, DenseMLP):
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    load_lin(lyr.moe, attr, f"{p}.mlp.{attr}.weight")
                lyr.moe.prepare_fast_weights()
            else:
                m = lyr.moe
                m.gate.weight.copy_(get(f"{p}.mlp.gate.weight").to(device))
                m.shared_gate_up.weight.copy_(torch.cat([get(f"{p}.mlp.shared_experts.gate_proj.weight"), get(f"{p}.mlp.shared_experts.up_proj.weight")], 0).to(device))
                m.shared_down.weight.copy_(get(f"{p}.mlp.shared_experts.down_proj.weight").to(device))
                for e in range(m.num_local):
                    ge = m.ep_rank * m.num_local + e
                    m.w_gate_up[e].copy_(torch.cat([get(f"{p}.mlp.experts.{ge}.gate_proj.weight"), get(f"{p}.mlp.experts.{ge}.up_proj.weight")], 0).to(device))
                    m.w_down[e].copy_(get(f"{p}.mlp.experts.{ge}.down_proj.weight").to(device))
