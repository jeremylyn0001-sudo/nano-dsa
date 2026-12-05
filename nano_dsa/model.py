"""DeepSeek-V3.2 MLA + DSA (Lightning Indexer, Matrix Absorption, IndexShare) + Dense/MoE model."""

from dataclasses import dataclass
from enum import Enum
import math
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .kernels.cuda_ops import fast_topk, fp8_absorb_o, fp8_absorb_q, fused_rmsnorm, fused_rope
from .kernels.dsa_decode import dsa_indexer_score_paged, dsa_sparse_decode, store_three_stream_kv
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
    shared_topk: torch.Tensor | None = None
    # Ablation switches (defaults = optimal lossless path)
    use_packed_bmm: bool = True
    block_h: int = 16
    reuse_workspace: bool = True
    use_cuda_ops: bool = True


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
    """DeepSeek-V3.2 Lightning Indexer selecting Top-K historical tokens."""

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

    def select_prefill(self, q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        L = q.shape[0]
        scores = (F.relu(torch.einsum("lhd,sd->lhs", q.float(), k.float())) * w.unsqueeze(-1)).sum(1)
        causal = torch.triu(torch.ones((L, L), device=q.device, dtype=torch.bool), diagonal=1)
        return scores.masked_fill(causal, float("-inf")).topk(min(self.topk, L), dim=-1).indices.to(torch.int32)

    def select_decode(self, q, w, idx_k_pool, block_table, seq_lens, max_seq_len: int, use_cuda_ops: bool = True) -> torch.Tensor:
        scores = dsa_indexer_score_paged(q, w, idx_k_pool, block_table, seq_lens, max_seq_len)
        return fast_topk(scores, min(self.topk, max_seq_len), use_cuda_ext=use_cuda_ops)


class MLADSA(nn.Module):
    """Multi-head Latent Attention with Matrix Absorption, Top-K Sparse Decoding, IndexShare, and FP8 fast path."""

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

    def _prefill_seq(self, q_nope, q_rope, c_kv, k_rope, topk_idx) -> torch.Tensor:
        L = c_kv.shape[0]
        k_nope, v = self.kv_b_proj(c_kv).view(L, self.num_heads, self.d_nope + self.d_v).split([self.d_nope, self.d_v], -1)
        scores = (torch.einsum("qhd,khd->hqk", q_nope.float(), k_nope.float()) + torch.einsum("qhr,kr->hqk", q_rope.float(), k_rope.float())) * self.sm_scale
        mask = torch.full((L, L), float("-inf"), device=c_kv.device).scatter_(-1, topk_idx.long(), 0.0)
        causal = torch.triu(torch.ones((L, L), device=c_kv.device, dtype=torch.bool), diagonal=1)
        probs = torch.softmax((scores + mask.unsqueeze(0)).masked_fill(causal.unsqueeze(0), float("-inf")), dim=-1).to(v.dtype)
        return torch.einsum("hqk,khv->qhv", probs, v)

    def _decode_expanded_masked(self, q_nope, q_rope, kv_pool, kr_pool, ctx: ForwardContext, topk_idx) -> torch.Tensor:
        bsz, page = q_nope.shape[0], kv_pool.shape[1]
        pos = torch.arange(ctx.max_seq_len, device=q_nope.device)[None, :].expand(bsz, -1)
        safe = pos.clamp(max=max(ctx.max_seq_len - 1, 0))
        phys = ctx.block_table.gather(1, (safe // page).long())
        c_all, kr_all = kv_pool[phys, (safe % page).long()], kr_pool[phys, (safe % page).long()]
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
            c_q = self.q_a_norm(q_a_raw)
        else:
            c_q = self.q_a_norm(self.q_a_proj(x))
            kv_lat_raw, k_rope_raw = self.kv_a_proj(x).split([self.d_c, self.d_rope], dim=-1)

        q_nope, q_rope = self.q_b_proj(c_q).view(t, self.num_heads, self.d_nope + self.d_rope).split([self.d_nope, self.d_rope], -1)
        q_rope = rope_mla(q_rope, ctx.positions, interleaved=True)
        kv_latent = self.kv_a_norm(kv_lat_raw)
        k_rope = rope_mla(k_rope_raw, ctx.positions, interleaved=True)

        kv_pool, kr_pool, idx_pool = ctx.kv_cache.layer_views(self.layer_idx)
        run_idx = ctx.attn_mode in (AttnMode.EXPANDED_MASKED, AttnMode.ABSORBED_NO_SHARE) or self.is_indexer_producer or ctx.shared_topk is None
        q_idx = k_idx = w_idx = None
        if run_idx:
            q_idx, k_idx, w_idx = self.indexer.project_qk(x, c_q, ctx.positions, rope_idx)
        store_three_stream_kv(kv_latent, k_rope, k_idx if idx_pool is not None else None, kv_pool, kr_pool, idx_pool, ctx.slot_mapping)

        if ctx.is_prefill:
            cu = ctx.cu_seqlens or [0, t]
            outs, topks = [], []
            for i in range(len(cu) - 1):
                s, e = cu[i], cu[i + 1]
                tk = self.indexer.select_prefill(q_idx[s:e], k_idx[s:e], w_idx[s:e]) if run_idx else ctx.shared_topk[i]
                if run_idx:
                    topks.append(tk)
                outs.append(self._prefill_seq(q_nope[s:e], q_rope[s:e], kv_latent[s:e], k_rope[s:e], tk))
            if run_idx:
                ctx.shared_topk = topks
            attn_out = torch.cat(outs, dim=0)
        else:
            if run_idx:
                pool = idx_pool if idx_pool is not None else ctx.kv_cache.index_k[0]
                if idx_pool is None:
                    store_three_stream_kv(kv_latent, k_rope, k_idx, kv_pool, kr_pool, pool, ctx.slot_mapping)
                topk = self.indexer.select_decode(q_idx, w_idx, pool, ctx.block_table, ctx.seq_lens, ctx.max_seq_len, use_cuda_ops=ctx.use_cuda_ops)
                ctx.shared_topk = topk
            else:
                topk = ctx.shared_topk

            if ctx.attn_mode == AttnMode.EXPANDED_MASKED:
                attn_out = self._decode_expanded_masked(q_nope, q_rope, kv_pool, kr_pool, ctx, topk)
            else:
                splits = 1 if ctx.attn_mode == AttnMode.ABSORBED_NOSPLIT else ctx.num_splits
                if self._kv_b_fp8 is not None and ctx.use_cuda_ops and self.d_nope == 128 and self.d_c == 512:
                    q_abs = fp8_absorb_q(q_nope, self._kv_b_fp8, self._kv_b_scale)
                elif ctx.use_packed_bmm and self._w_uk is not None:
                    q_abs = torch.bmm(q_nope.transpose(0, 1), self._w_uk).transpose(0, 1)
                else:
                    w = self.kv_b_proj.weight.view(self.num_heads, self.d_nope + self.d_v, self.d_c)
                    q_abs = torch.einsum("bhd,hdc->bhc", q_nope, w[:, : self.d_nope, :])
                o_lat = dsa_sparse_decode(
                    q_abs, q_rope, kv_pool, kr_pool, ctx.block_table, topk, ctx.seq_lens,
                    self.sm_scale, num_splits=splits, block_h=ctx.block_h, reuse_workspace=ctx.reuse_workspace,
                )
                if self._kv_b_fp8 is not None and ctx.use_cuda_ops and self.d_v == 128 and self.d_c == 512:
                    attn_out = fp8_absorb_o(o_lat, self._kv_b_fp8, self._kv_b_scale)
                elif ctx.use_packed_bmm and self._w_uv_t is not None:
                    attn_out = torch.bmm(o_lat.transpose(0, 1), self._w_uv_t).transpose(0, 1)
                else:
                    attn_out = torch.einsum("bhc,hvc->bhv", o_lat, w[:, self.d_nope :, :])

        return self.o_proj(attn_out.reshape(t, -1))


class DenseMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj((F.silu(self.gate_proj(x).float()) * self.up_proj(x).float()).to(x.dtype))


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

    def forward(self, x: torch.Tensor, ctx: ForwardContext, rope_mla: RotaryEmbedding, rope_idx: RotaryEmbedding) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), ctx, rope_mla, rope_idx)
        return x + self.moe(self.ffn_norm(x))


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
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h, ctx, self.rope_mla, self.rope_idx)
        return self.lm_head(self.norm(h))
