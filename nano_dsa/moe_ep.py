"""MoE Expert Parallelism (EP) supporting 4 comparable modes:
dense | padded_ep | packed_ep_loop | packed_ep_grouped
"""

from dataclasses import dataclass
from enum import Enum
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .kernels.grouped_moe import grouped_swiglu_moe


class MoEEPMode(str, Enum):
    DENSE = "dense"
    PADDED_EP = "padded_ep"
    PACKED_EP_LOOP = "packed_ep_loop"
    PACKED_EP_GROUPED = "packed_ep_grouped"


@dataclass
class EPStats:
    control_ms: float = 0.0
    total_ms: float = 0.0
    sent_tokens: int = 0
    padded_tokens: int = 0

    @property
    def control_overhead_pct(self) -> float:
        return 100.0 * self.control_ms / max(self.total_ms, 1e-6)


class PackedMoEExpertParallel(nn.Module):
    def __init__(self, cfg: ModelConfig, ep_group: dist.ProcessGroup | None = None, mode: MoEEPMode = MoEEPMode.PACKED_EP_GROUPED):
        super().__init__()
        self.mode, self.ep_group = MoEEPMode(mode), ep_group
        use_dist = dist.is_initialized() and self.mode != MoEEPMode.DENSE
        self.ep_size = dist.get_world_size(ep_group) if use_dist else 1
        self.ep_rank = dist.get_rank(ep_group) if use_dist else 0
        assert cfg.num_routed_experts % self.ep_size == 0

        self.num_experts = cfg.num_routed_experts
        self.num_local = cfg.num_routed_experts // self.ep_size
        self.top_k = cfg.num_experts_per_tok
        d, inter = cfg.hidden_size, cfg.moe_intermediate_size

        self.gate = nn.Linear(d, self.num_experts, bias=False)
        self.w_gate_up = nn.Parameter(torch.empty(self.num_local, 2 * inter, d))
        self.w_down = nn.Parameter(torch.empty(self.num_local, d, inter))
        sh = inter * cfg.num_shared_experts
        self.shared_gate_up = nn.Linear(d, 2 * sh, bias=False) if sh > 0 else None
        self.shared_down = nn.Linear(sh, d, bias=False) if sh > 0 else None
        self.profile_control = False
        self.last_stats = EPStats()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for p in self.parameters():
            nn.init.normal_(p, std=0.02)

    def load_from_dense(self, dense: "PackedMoEExpertParallel") -> None:
        lo, hi = self.ep_rank * self.num_local, (self.ep_rank + 1) * self.num_local
        with torch.no_grad():
            self.gate.weight.copy_(dense.gate.weight)
            self.w_gate_up.copy_(dense.w_gate_up[lo:hi])
            self.w_down.copy_(dense.w_down[lo:hi])
            if self.shared_gate_up is not None and dense.shared_gate_up is not None:
                self.shared_gate_up.weight.copy_(dense.shared_gate_up.weight)
                self.shared_down.weight.copy_(dense.shared_down.weight)

    def _local_loop(self, x: torch.Tensor, local_eids: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for eid in range(self.num_local):
            m = local_eids == eid
            if m.any():
                g, u = F.linear(x[m], self.w_gate_up[eid]).chunk(2, dim=-1)
                out[m] = F.linear((F.silu(g.float()) * u.float()).to(x.dtype), self.w_down[eid])
        return out

    def _forward_dense(self, x: torch.Tensor, topk_ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        n, d = x.shape
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            g, u = torch.einsum("nd,nkid->nki", x, self.w_gate_up[topk_ids]).chunk(2, dim=-1)
            y = torch.einsum("nki,nkdi->nkd", (F.silu(g.float()) * u.float()).to(x.dtype), self.w_down[topk_ids])
            return (y.float() * weights.unsqueeze(-1)).sum(dim=1).to(x.dtype)
        flat_e, flat_w = topk_ids.reshape(-1), weights.reshape(-1)
        tok_idx = torch.arange(n, device=x.device).repeat_interleave(self.top_k)
        order = torch.argsort(flat_e, stable=True)
        y = grouped_swiglu_moe(x[tok_idx[order]], torch.bincount(flat_e, minlength=self.num_local), self.w_gate_up, self.w_down)
        out = torch.zeros((n, d), device=x.device, dtype=torch.float32)
        out.index_add_(0, tok_idx[order], y.float() * flat_w[order].unsqueeze(-1))
        return out.to(x.dtype)

    def _forward_padded_ep(self, x: torch.Tensor, topk_ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        n, d = x.shape
        cap = n * self.top_k
        flat_e, flat_w = topk_ids.reshape(-1), weights.reshape(-1)
        tok_idx = torch.arange(n, device=x.device).repeat_interleave(self.top_k)
        dest = flat_e // self.num_local

        send_x = torch.zeros((self.ep_size, cap, d), device=x.device, dtype=x.dtype)
        send_e = torch.full((self.ep_size, cap), -1, device=x.device, dtype=torch.int64)
        send_pos = []
        for r in range(self.ep_size):
            idx = torch.nonzero(dest == r, as_tuple=False).squeeze(-1)
            if (c := idx.numel()) > 0:
                send_x[r, :c], send_e[r, :c] = x[tok_idx[idx]], flat_e[idx] - r * self.num_local
            send_pos.append(idx)

        recv_x, recv_e = (torch.empty_like(send_x), torch.empty_like(send_e)) if self.ep_size > 1 else (send_x, send_e)
        if self.ep_size > 1:
            dist.all_to_all_single(recv_x, send_x, group=self.ep_group)
            dist.all_to_all_single(recv_e, send_e, group=self.ep_group)

        recv_y = torch.zeros_like(recv_x)
        valid = recv_e.view(-1) >= 0
        if valid.any():
            recv_y.view(-1, d)[valid] = self._local_loop(recv_x.view(-1, d)[valid], recv_e.view(-1)[valid])

        back_y = torch.empty_like(recv_y) if self.ep_size > 1 else recv_y
        if self.ep_size > 1:
            dist.all_to_all_single(back_y, recv_y, group=self.ep_group)

        out = torch.zeros((n, d), device=x.device, dtype=torch.float32)
        for r, idx in enumerate(send_pos):
            if (c := idx.numel()) > 0:
                out.index_add_(0, tok_idx[idx], back_y[r, :c].float() * flat_w[idx].unsqueeze(-1))
        self.last_stats = EPStats(sent_tokens=cap, padded_tokens=self.ep_size * cap)
        return out.to(x.dtype)

    def _forward_packed_ep(self, x: torch.Tensor, topk_ids: torch.Tensor, weights: torch.Tensor, grouped: bool) -> torch.Tensor:
        use_ev = self.profile_control and x.is_cuda
        if use_ev:
            ev_s, ev_c, ev_e = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            ev_s.record()

        n, d = x.shape
        flat_e, flat_w = topk_ids.reshape(-1), weights.reshape(-1)
        tok_idx = torch.arange(n, device=x.device).repeat_interleave(self.top_k)

        # Control plane: exact per-rank token counts
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        send_cnt = torch.bincount(sorted_e, minlength=self.num_experts).view(self.ep_size, self.num_local).sum(dim=1)
        if self.ep_size > 1:
            recv_cnt = torch.empty_like(send_cnt)
            dist.all_to_all_single(recv_cnt, send_cnt, group=self.ep_group)
            send_sp, recv_sp = send_cnt.tolist(), recv_cnt.tolist()
        else:
            send_sp = recv_sp = send_cnt.tolist()
        if use_ev:
            ev_c.record()

        # Data plane: packed zero-padding dispatch
        send_x, send_le = x[tok_idx[order]].contiguous(), (sorted_e % self.num_local).contiguous()
        total_recv = sum(recv_sp)
        if self.ep_size > 1:
            recv_x = torch.empty((total_recv, d), device=x.device, dtype=x.dtype)
            recv_le = torch.empty((total_recv,), device=x.device, dtype=send_le.dtype)
            dist.all_to_all_single(recv_x, send_x, recv_sp, send_sp, group=self.ep_group)
            dist.all_to_all_single(recv_le, send_le, recv_sp, send_sp, group=self.ep_group)
        else:
            recv_x, recv_le = send_x, send_le

        if total_recv == 0:
            recv_y = torch.empty_like(recv_x)
        elif grouped:
            lo = torch.argsort(recv_le, stable=True)
            y_s = grouped_swiglu_moe(recv_x[lo], torch.bincount(recv_le, minlength=self.num_local), self.w_gate_up, self.w_down)
            recv_y = torch.empty_like(recv_x)
            recv_y[lo] = y_s
        else:
            recv_y = self._local_loop(recv_x, recv_le)

        back_y = torch.empty_like(send_x) if self.ep_size > 1 else recv_y
        if self.ep_size > 1:
            dist.all_to_all_single(back_y, recv_y, send_sp, recv_sp, group=self.ep_group)

        out = torch.zeros((n, d), device=x.device, dtype=torch.float32)
        out.index_add_(0, tok_idx[order], back_y.float() * flat_w[order].unsqueeze(-1))
        if use_ev:
            ev_e.record()
            torch.cuda.synchronize()
            self.last_stats = EPStats(ev_s.elapsed_time(ev_c), ev_s.elapsed_time(ev_e), n * self.top_k, n * self.top_k)
        return out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        xf = x.reshape(-1, orig[-1])
        probs = torch.softmax(self.gate(xf).float(), dim=-1)
        weights, topk_ids = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-9)

        if self.mode == MoEEPMode.DENSE:
            routed = self._forward_dense(xf, topk_ids, weights)
        elif self.mode == MoEEPMode.PADDED_EP:
            routed = self._forward_padded_ep(xf, topk_ids, weights)
        else:
            routed = self._forward_packed_ep(xf, topk_ids, weights, grouped=(self.mode == MoEEPMode.PACKED_EP_GROUPED))

        if self.shared_gate_up is not None:
            g, u = self.shared_gate_up(xf).chunk(2, dim=-1)
            routed = routed + self.shared_down((F.silu(g.float()) * u.float()).to(xf.dtype))
        return routed.view(orig)
