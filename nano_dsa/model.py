"""DeepSeek-V3.2 MLA + DSA (Lightning Indexer, Matrix Absorption, IndexShare, Chunked Flash-DSA Prefill, FP8)."""

from dataclasses import dataclass
from enum import Enum
import math
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .kernels.cuda_ops import (
    fast_topk,
    fp8_absorb_o,
    fp8_absorb_q,
    fused_add_rmsnorm,
    fused_rmsnorm,
    fused_rope,
    fused_swiglu,
)
from .kernels.dsa_decode import (
    dsa_indexer_prefill_paged,
    dsa_indexer_score_paged,
    dsa_sparse_decode,
    store_three_stream_kv,
)
from .kernels.fp8_linear import FP8BlockLinear, fp8_block_linear
from .kv_cache import ThreeStreamKVCache
from .moe_ep import MoEEPMode, PackedMoEExpertParallel


class AttnMode(str, Enum):
    EXPANDED_MASKED = "expanded_masked"
    ABSORBED_NO_SHARE = "absorbed_no_share"
    ABSORBED_NOSPLIT = "absorbed_nosplit"
    ABSORBED_SPLITK = "absorbed_splitk"


@dataclass
class ForwardContext:
    is_prefill: bool
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    max_seq_len: int
    kv_cache: ThreeStreamKVCache
    cu_seqlens: list[int] | None = None
    attn_mode: AttnMode = AttnMode.ABSORBED_SPLITK
    num_splits: int | None = None
    shared_topk: torch.Tensor | list[torch.Tensor] | None = None
    # Ablation & prefill switches (defaults = optimal lossless path)
    use_packed_bmm: bool = True
    block_h: int = 16
    reuse_workspace: bool = True
    use_cuda_ops: bool = True
    prefill_chunk_size: int = 512


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, use_cuda_ext: bool = True) -> torch.Tensor:
        return fused_rmsnorm(x, self.weight, self.eps, use_cuda_ext=use_cuda_ext)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_pos: int, theta: float = 10000.0):
        super().__init__()
        freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)))
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, interleaved: bool = True, use_cuda_ext: bool = True) -> torch.Tensor:
        return fused_rope(x, self.cos, self.sin, positions, interleaved=interleaved, use_cuda_ext=use_cuda_ext)


class LightningIndexer(nn.Module):
    """DeepSeek-V3.2 Lightning Indexer selecting Top-K historical tokens (Paged Prefill & Decode)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads, self.head_dim, self.topk = cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk
        self.scale = (self.head_dim ** -0.5) / math.sqrt(self.n_heads)
        self.wq = nn.Linear(cfg.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.weights_proj = nn.Linear(cfg.hidden_size, self.n_heads, bias=False)

    def project_qk(self, x: torch.Tensor, c_q: torch.Tensor, pos: torch.Tensor, rope: RotaryEmbedding):
        q = rope(self.wq(c_q).view(x.shape[0], self.n_heads, self.head_dim), pos, interleaved=False)
        k = rope(self.k_norm(self.wk(x)), pos, interleaved=False)
        return q, k, self.weights_proj(x).float() * self.scale

    def select_prefill_paged(self, q, w, idx_k_pool, bt_1d, q_pos, seq_len: int, idx_k_scale=None, use_cuda_ops: bool = True) -> torch.Tensor:
        scores = dsa_indexer_prefill_paged(q, w, idx_k_pool, bt_1d, q_pos, seq_len, idx_k_scale)
        return fast_topk(scores, min(self.topk, seq_len), use_cuda_ext=use_cuda_ops)

    def select_decode(self, q, w, idx_k_pool, block_table, seq_lens, max_seq_len: int, idx_k_scale=None, use_cuda_ops: bool = True) -> torch.Tensor:
        scores = dsa_indexer_score_paged(q, w, idx_k_pool, block_table, seq_lens, max_seq_len, idx_k_scale)
        return fast_topk(scores, min(self.topk, max_seq_len), use_cuda_ext=use_cuda_ops)


class MLADSA(nn.Module):
    """Multi-head Latent Attention with Matrix Absorption, Top-K Sparse Flash-DSA, IndexShare, and FP8 fast path."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg, self.layer_idx = cfg, layer_idx
        self.num_heads, self.d_c = cfg.num_heads, cfg.kv_lora_rank
        self.d_nope, self.d_rope, self.d_v = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
        self.sm_scale = (self.d_nope + self.d_rope) ** -0.5

        self.q_a_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, self.num_heads * cfg.qk_head_dim, bias=False)
        self.kv_a_proj = nn.Linear(cfg.hidden_size, self.d_c + self.d_rope, bias=False)
        self.kv_a_norm = RMSNorm(self.d_c, cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.d_c, self.num_heads * (self.d_nope + self.d_v), bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.d_v, cfg.hidden_size, bias=False)

        self.is_indexer_producer = layer_idx in cfg.indexer_layer_map()
        self.indexer = LightningIndexer(cfg)
        self._w_uk = self._w_uv_t = self._qkv_a_w = self._qkv_a_fp8 = self._qkv_a_scale = None
        self._kv_b_fp8 = self._kv_b_scale = None

    def prepare_fast_weights(self) -> None:
        if isinstance(self.kv_b_proj, FP8BlockLinear):
            self._kv_b_fp8, self._kv_b_scale = self.kv_b_proj.weight_fp8, self.kv_b_proj.weight_scale_inv
            self._w_uk = self._w_uv_t = None
        else:
            w = self.kv_b_proj.weight.detach().view(self.num_heads, self.d_nope + self.d_v, self.d_c)
            self._w_uk = w[:, : self.d_nope, :].contiguous()
            self._w_uv_t = w[:, self.d_nope :, :].transpose(1, 2).contiguous()
            self._kv_b_fp8 = self._kv_b_scale = None
        if isinstance(self.q_a_proj, FP8BlockLinear) and isinstance(self.kv_a_proj, FP8BlockLinear):
            self._qkv_a_fp8 = torch.cat([self.q_a_proj.weight_fp8, self.kv_a_proj.weight_fp8], dim=0).contiguous()
            self._qkv_a_scale = torch.cat([self.q_a_proj.weight_scale_inv, self.kv_a_proj.weight_scale_inv], dim=0).contiguous()
            self._qkv_a_w = None
        else:
            self._qkv_a_w = torch.cat([self.q_a_proj.weight.detach(), self.kv_a_proj.weight.detach()], dim=0).contiguous()
            self._qkv_a_fp8 = self._qkv_a_scale = None

    def _absorb_q(self, q_nope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if self._kv_b_fp8 is not None and ctx.use_cuda_ops and self.d_nope == 128 and self.d_c == 512:
            return fp8_absorb_q(q_nope, self._kv_b_fp8, self._kv_b_scale)
        if ctx.use_packed_bmm:
            if self._w_uk is None or self._w_uk.device != q_nope.device or self._w_uk.dtype != q_nope.dtype:
                self.prepare_fast_weights()
            return torch.bmm(q_nope.transpose(0, 1), self._w_uk).transpose(0, 1)
        w = self.kv_b_proj.weight.view(self.num_heads, self.d_nope + self.d_v, self.d_c)
        return torch.einsum("bhd,hdc->bhc", q_nope, w[:, : self.d_nope, :])

    def _absorb_o(self, o_lat: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        if self._kv_b_fp8 is not None and ctx.use_cuda_ops and self.d_v == 128 and self.d_c == 512:
            return fp8_absorb_o(o_lat, self._kv_b_fp8, self._kv_b_scale)
        if ctx.use_packed_bmm and self._w_uv_t is not None:
            return torch.bmm(o_lat.transpose(0, 1), self._w_uv_t).transpose(0, 1)
        w = self.kv_b_proj.weight.view(self.num_heads, self.d_nope + self.d_v, self.d_c)
        return torch.einsum("bhc,hvc->bhv", o_lat, w[:, self.d_nope :, :])

    def _decode_expanded_masked(self, q_nope, q_rope, kv_pool, kr_pool, kv_scale, ctx: ForwardContext, topk_idx) -> torch.Tensor:
        bsz, page = q_nope.shape[0], kv_pool.shape[1]
        pos = torch.arange(ctx.max_seq_len, device=q_nope.device)[None, :].expand(bsz, -1)
        safe = pos.clamp(max=max(ctx.max_seq_len - 1, 0))
        phys = ctx.block_table.gather(1, (safe // page).long())
        c_all = kv_pool[phys, (safe % page).long()]
        if kv_scale is not None:
            c_all = (c_all.float() * kv_scale[phys, (safe % page).long()].unsqueeze(-1)).to(q_nope.dtype)
        kr_all = kr_pool[phys, (safe % page).long()]
        k_nope, v = self.kv_b_proj(c_all).view(bsz, ctx.max_seq_len, self.num_heads, self.d_nope + self.d_v).split([self.d_nope, self.d_v], -1)
        scores = (torch.einsum("bhd,blhd->bhl", q_nope.float(), k_nope.float()) + torch.einsum("bhr,blr->bhl", q_rope.float(), kr_all.float())) * self.sm_scale
        mask = torch.full((bsz, ctx.max_seq_len), float("-inf"), device=q_nope.device).scatter_(-1, topk_idx.long().clamp(min=0), 0.0)
        probs = torch.nan_to_num(torch.softmax((scores + mask[:, None, :]).masked_fill(~(pos < ctx.seq_lens[:, None])[:, None, :], float("-inf")), dim=-1), nan=0.0)
        return torch.einsum("bhl,blhv->bhv", probs, v.float()).to(q_nope.dtype)

    def forward(self, x: torch.Tensor, ctx: ForwardContext, rope_mla: RotaryEmbedding, rope_idx: RotaryEmbedding) -> torch.Tensor:
        t = x.shape[0]
        if ctx.use_packed_bmm:
            if self._qkv_a_fp8 is not None:
                raw = fp8_block_linear(x, self._qkv_a_fp8, self._qkv_a_scale)
            else:
                if self._qkv_a_w is None or self._qkv_a_w.device != x.device or self._qkv_a_w.dtype != x.dtype:
                    self.prepare_fast_weights()
                raw = F.linear(x, self._qkv_a_w)
            q_a_raw, kv_lat_raw, k_rope_raw = raw.split([self.cfg.q_lora_rank, self.d_c, self.d_rope], dim=-1)
            c_q = self.q_a_norm(q_a_raw, ctx.use_cuda_ops)
        else:
            c_q = self.q_a_norm(self.q_a_proj(x), ctx.use_cuda_ops)
            kv_lat_raw, k_rope_raw = self.kv_a_proj(x).split([self.d_c, self.d_rope], dim=-1)

        q_nope, q_rope = self.q_b_proj(c_q).view(t, self.num_heads, self.d_nope + self.d_rope).split([self.d_nope, self.d_rope], -1)
        q_rope = rope_mla(q_rope, ctx.positions, interleaved=True, use_cuda_ext=ctx.use_cuda_ops)
        kv_latent = self.kv_a_norm(kv_lat_raw, ctx.use_cuda_ops)
        k_rope = rope_mla(k_rope_raw, ctx.positions, interleaved=True, use_cuda_ext=ctx.use_cuda_ops)

        kv_pool, kr_pool, idx_pool = ctx.kv_cache.layer_views(self.layer_idx)
        kv_scale, idx_scale = ctx.kv_cache.layer_scales(self.layer_idx)
        run_idx = ctx.attn_mode in (AttnMode.EXPANDED_MASKED, AttnMode.ABSORBED_NO_SHARE) or self.is_indexer_producer or ctx.shared_topk is None
        q_idx = k_idx = w_idx = None
        if run_idx:
            q_idx, k_idx, w_idx = self.indexer.project_qk(x, c_q, ctx.positions, rope_idx)
        use_pool = idx_pool if idx_pool is not None else (ctx.kv_cache.index_k[0] if run_idx else None)
        use_isc = idx_scale if idx_pool is not None else (ctx.kv_cache.idx_scale[0] if (run_idx and ctx.kv_cache.is_fp8) else None)
        store_three_stream_kv(kv_latent, k_rope, k_idx if use_pool is not None else None, kv_pool, kr_pool, use_pool, ctx.slot_mapping, kv_scale, use_isc)

        if ctx.is_prefill:
            cu = ctx.cu_seqlens or [0, t]
            outs, topks = [], []
            for i in range(len(cu) - 1):
                s, e = cu[i], cu[i + 1]
                q_len = e - s
                seq_len = ctx.max_seq_len if len(cu) == 2 else int(ctx.seq_lens[i].item())
                bt_i = ctx.block_table[i]
                seq_tks = []
                for cs in range(0, q_len, ctx.prefill_chunk_size):
                    ce = min(cs + ctx.prefill_chunk_size, q_len)
                    q_pos = ctx.positions[s + cs : s + ce]
                    if run_idx:
                        tk = self.indexer.select_prefill_paged(q_idx[s + cs : s + ce], w_idx[s + cs : s + ce], use_pool, bt_i, q_pos, seq_len, use_isc, ctx.use_cuda_ops)
                        seq_tks.append(tk)
                    else:
                        tk = ctx.shared_topk[i][cs:ce]
                    q_abs = self._absorb_q(q_nope[s + cs : s + ce], ctx)
                    o_lat = dsa_sparse_decode(
                        q_abs, q_rope[s + cs : s + ce], kv_pool, kr_pool, bt_i.unsqueeze(0).expand(ce - cs, -1), tk,
                        (q_pos + 1).to(torch.int32), self.sm_scale,
                        num_splits=1 if (ce - cs) >= 16 else ctx.num_splits,
                        block_h=ctx.block_h, reuse_workspace=False, kv_lat_scale=kv_scale,
                    )
                    outs.append(self._absorb_o(o_lat, ctx))
                if run_idx:
                    topks.append(torch.cat(seq_tks, dim=0) if len(seq_tks) > 1 else seq_tks[0])
            if run_idx:
                ctx.shared_topk = topks
            attn_out = torch.cat(outs, dim=0)
        else:
            if run_idx:
                topk = self.indexer.select_decode(q_idx, w_idx, use_pool, ctx.block_table, ctx.seq_lens, ctx.max_seq_len, use_isc, ctx.use_cuda_ops)
                ctx.shared_topk = topk
            else:
                topk = ctx.shared_topk

            if ctx.attn_mode == AttnMode.EXPANDED_MASKED:
                attn_out = self._decode_expanded_masked(q_nope, q_rope, kv_pool, kr_pool, kv_scale, ctx, topk)
            else:
                splits = 1 if ctx.attn_mode == AttnMode.ABSORBED_NOSPLIT else ctx.num_splits
                q_abs = self._absorb_q(q_nope, ctx)
                o_lat = dsa_sparse_decode(
                    q_abs, q_rope, kv_pool, kr_pool, ctx.block_table, topk, ctx.seq_lens,
                    self.sm_scale, num_splits=splits, block_h=ctx.block_h, reuse_workspace=ctx.reuse_workspace, kv_lat_scale=kv_scale,
                )
                attn_out = self._absorb_o(o_lat, ctx)

        return self.o_proj(attn_out.reshape(t, -1))


class DenseMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self._gate_up_fp8 = self._gate_up_scale = self._gate_up_w = None

    def prepare_fast_weights(self) -> None:
        if isinstance(self.gate_proj, FP8BlockLinear) and isinstance(self.up_proj, FP8BlockLinear):
            self._gate_up_fp8 = torch.cat([self.gate_proj.weight_fp8, self.up_proj.weight_fp8], dim=0).contiguous()
            self._gate_up_scale = torch.cat([self.gate_proj.weight_scale_inv, self.up_proj.weight_scale_inv], dim=0).contiguous()
            self._gate_up_w = None
        else:
            self._gate_up_w = torch.cat([self.gate_proj.weight.detach(), self.up_proj.weight.detach()], dim=0).contiguous()
            self._gate_up_fp8 = self._gate_up_scale = None

    def forward(self, x: torch.Tensor, use_cuda_ext: bool = True) -> torch.Tensor:
        if self._gate_up_fp8 is not None:
            gu = fp8_block_linear(x, self._gate_up_fp8, self._gate_up_scale)
        else:
            if self._gate_up_w is None or self._gate_up_w.device != x.device or self._gate_up_w.dtype != x.dtype:
                self.prepare_fast_weights()
            gu = F.linear(x, self._gate_up_w)
        return self.down_proj(fused_swiglu(gu, use_cuda_ext=use_cuda_ext))


class DeepSeekDSABlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int, ep_group: dist.ProcessGroup | None, ep_mode: MoEEPMode):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = MLADSA(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.moe = (
            DenseMLP(cfg.hidden_size, cfg.intermediate_size)
            if (layer_idx < cfg.first_k_dense_replace and cfg.intermediate_size > 0)
            else PackedMoEExpertParallel(cfg, ep_group=ep_group, mode=ep_mode)
        )

    def forward(
        self,
        x: torch.Tensor,
        ctx: ForwardContext,
        rope_mla: RotaryEmbedding,
        rope_idx: RotaryEmbedding,
        residual: torch.Tensor | None = None,
        return_residual: bool = False,
    ):
        if residual is None:
            h_norm, residual = self.attn_norm(x, ctx.use_cuda_ops), x
        else:
            h_norm, residual = fused_add_rmsnorm(x, residual, self.attn_norm.weight, self.attn_norm.eps, ctx.use_cuda_ops)
        h = self.attn(h_norm, ctx, rope_mla, rope_idx)
        h_norm, residual = fused_add_rmsnorm(h, residual, self.ffn_norm.weight, self.ffn_norm.eps, ctx.use_cuda_ops)
        out = self.moe(h_norm, ctx.use_cuda_ops) if isinstance(self.moe, DenseMLP) else self.moe(h_norm)
        return (out, residual) if return_residual else (residual + out)


class DeepSeekDSAModel(nn.Module):
    def __init__(self, cfg: ModelConfig, ep_group: dist.ProcessGroup | None = None, ep_mode: MoEEPMode = MoEEPMode.DENSE):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DeepSeekDSABlock(cfg, i, ep_group, ep_mode) for i in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rope_mla = RotaryEmbedding(cfg.qk_rope_head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.rope_idx = RotaryEmbedding(cfg.index_head_dim, cfg.max_position_embeddings, cfg.rope_theta)

    def forward(self, input_ids: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        ctx.shared_topk = None
        h, residual = self.embed(input_ids), None
        for layer in self.layers:
            h, residual = layer(h, ctx, self.rope_mla, self.rope_idx, residual=residual, return_residual=True)
        h, _ = fused_add_rmsnorm(h, residual, self.norm.weight, self.norm.eps, ctx.use_cuda_ops)
        return self.lm_head(h)
