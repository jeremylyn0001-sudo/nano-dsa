"""Minimal L2 Pinned CPU RAM Offload Store for MLA Three-Stream KV Prefix Cache.

References:
  - Mooncake (FAST '25) / LMCache / SGLang HiCache: L1 GPU HBM -> L2 Pinned Host DRAM KV tiering
  - Exploits DeepSeek MLA latent compression (1,152 B/tok/layer) for sub-ms PCIe DMA reload vs Prefill.
"""

from collections import OrderedDict
from dataclasses import dataclass
import torch


@dataclass
class _CPUBlock:
    tenant_id: str
    token_ids: tuple[int, ...]
    kv_latent: torch.Tensor
    k_rope: torch.Tensor
    index_k: torch.Tensor
    kv_scale: torch.Tensor | None = None
    idx_scale: torch.Tensor | None = None


class CPUPrefixStore:
    """O(1) LRU L2 prefix cache in pinned CPU memory with tenant isolation."""

    def __init__(self, max_blocks: int = 2048, tenant_isolation: bool = True, pin_memory: bool = True):
        self.max_blocks = max_blocks
        self.tenant_isolation = tenant_isolation
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self.entries: OrderedDict[int, _CPUBlock] = OrderedDict()
        self.offloads: int = 0
        self.hits: int = 0
        self.evictions: int = 0

    def _to_cpu(self, t: torch.Tensor) -> torch.Tensor:
        buf = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=self.pin_memory)
        buf.copy_(t, non_blocking=False)
        return buf

    def offload(self, prefix_hash: int, tenant_id: str, token_ids: tuple[int, ...], bid: int, kv_cache) -> None:
        if self.max_blocks <= 0 or prefix_hash == -1:
            return
        if prefix_hash in self.entries:
            self.entries.move_to_end(prefix_hash, last=True)
            return
        while len(self.entries) >= self.max_blocks:
            self.entries.popitem(last=False)
            self.evictions += 1
        self.entries[prefix_hash] = _CPUBlock(
            tenant_id=tenant_id,
            token_ids=token_ids,
            kv_latent=self._to_cpu(kv_cache.kv_latent[:, bid]),
            k_rope=self._to_cpu(kv_cache.k_rope[:, bid]),
            index_k=self._to_cpu(kv_cache.index_k[:, bid]),
            kv_scale=self._to_cpu(kv_cache.kv_scale[:, bid]) if kv_cache.is_fp8 else None,
            idx_scale=self._to_cpu(kv_cache.idx_scale[:, bid]) if kv_cache.is_fp8 else None,
        )
        self.offloads += 1

    def has(self, prefix_hash: int, chunk: tuple[int, ...], tenant_id: str) -> bool:
        ent = self.entries.get(prefix_hash)
        if ent is None or ent.token_ids != chunk:
            return False
        return (not self.tenant_isolation) or (ent.tenant_id == tenant_id)

    def load_into(self, prefix_hash: int, dst_bid: int, kv_cache) -> bool:
        ent = self.entries.get(prefix_hash)
        if ent is None:
            return False
        self.entries.move_to_end(prefix_hash, last=True)
        nb = kv_cache.kv_latent.is_cuda and self.pin_memory
        kv_cache.kv_latent[:, dst_bid].copy_(ent.kv_latent, non_blocking=nb)
        kv_cache.k_rope[:, dst_bid].copy_(ent.k_rope, non_blocking=nb)
        kv_cache.index_k[:, dst_bid].copy_(ent.index_k, non_blocking=nb)
        if kv_cache.is_fp8 and ent.kv_scale is not None:
            kv_cache.kv_scale[:, dst_bid].copy_(ent.kv_scale, non_blocking=nb)
            kv_cache.idx_scale[:, dst_bid].copy_(ent.idx_scale, non_blocking=nb)
        self.hits += 1
        return True

    def stats(self) -> dict[str, int]:
        return {
            "l2_blocks": len(self.entries),
            "l2_max_blocks": self.max_blocks,
            "l2_offloads": self.offloads,
            "l2_hits": self.hits,
            "l2_evictions": self.evictions,
        }
