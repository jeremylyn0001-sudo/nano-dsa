from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import time
import torch

from .config import ModelConfig
from .prefix_cache import CPUPrefixStore


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    prefix_hash: int = -1
    tenant_id: str = "default"
    token_ids: tuple[int, ...] = field(default_factory=tuple)
    hit_count: int = 0
    pin_until: float = 0.0
    cacheable: bool = True


class BlockManager:
    """O(1) LRU paged KV block allocator with tenant-isolated L1+L2 prefix cache & TTL pinning."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        tenant_isolation: bool = True,
        l2_store: CPUPrefixStore | None = None,
        kv_cache: "ThreeStreamKVCache | None" = None,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.tenant_isolation = tenant_isolation
        self.l2 = l2_store
        self.kv_cache = kv_cache
        self.blocks = [Block(i) for i in range(num_blocks)]
        # OrderedDict gives O(1) LRU pop (head), O(1) MRU re-insert (tail), and O(1) cache resurrection.
        # Unhashed / scan-resistant blocks are pushed to head so hot prefix blocks survive scans.
        self.free_ids: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_blocks))
        self.used_ids: set[int] = set()
        self.hash_to_id: dict[int, int] = {}
        self._tenant_block_refs: dict[str, dict[int, int]] = {}
        # Telemetry counters
        self.prefix_cache_hits: int = 0
        self.l2_cache_hits: int = 0
        self.prefix_cache_queries: int = 0
        self.evictions: int = 0

    def _hash_block(self, token_ids: tuple[int, ...], prev_hash: int = -1, tenant_id: str = "default") -> int:
        h = hashlib.blake2b(digest_size=8)
        if self.tenant_isolation:
            h.update(tenant_id.encode("utf-8"))
            h.update(b"\x00")
        if prev_hash != -1:
            h.update(prev_hash.to_bytes(8, "little", signed=True))
        for t in token_ids:
            h.update(int(t).to_bytes(4, "little", signed=False))
        return int.from_bytes(h.digest(), "little", signed=True)

    def prefix_key(self, token_ids: list[int] | tuple[int, ...], tenant_id: str = "default", max_blocks: int = 1) -> int:
        """Compute rolling prefix key over up to `max_blocks` full blocks (reusable by Prefix-Aware Routers)."""
        prev_hash = -1
        n_full = min(len(token_ids) // self.block_size, max_blocks)
        for i in range(n_full):
            chunk = tuple(token_ids[i * self.block_size : (i + 1) * self.block_size])
            prev_hash = self._hash_block(chunk, prev_hash, tenant_id)
        return prev_hash

    @property
    def num_free(self) -> int:
        return len(self.free_ids)

    @property
    def kv_utilization(self) -> float:
        return len(self.used_ids) / max(self.num_blocks, 1)

    @property
    def prefix_hit_rate(self) -> float:
        return (self.prefix_cache_hits + self.l2_cache_hits) / max(self.prefix_cache_queries, 1)

    def pin_prefix(self, token_ids: list[int] | tuple[int, ...], tenant_id: str = "default", ttl_s: float = 300.0) -> int:
        """Pin cached prefix blocks against eviction until `now + ttl_s` (Claude Code / Anthropic TTL style)."""
        deadline, prev_hash, pinned = time.perf_counter() + ttl_s, -1, 0
        for start in range(0, len(token_ids) - self.block_size + 1, self.block_size):
            chunk = tuple(token_ids[start : start + self.block_size])
            h = self._hash_block(chunk, prev_hash, tenant_id)
            bid = self.hash_to_id.get(h, -1)
            if bid == -1 or not self._matches_cached(bid, chunk, tenant_id):
                break
            self.blocks[bid].pin_until = max(self.blocks[bid].pin_until, deadline)
            if bid in self.free_ids:
                self.free_ids.move_to_end(bid, last=True)
            pinned += 1
            prev_hash = h
        return pinned

    def tenant_active_blocks(self, tenant_id: str) -> int:
        """Return exact count of unique physical blocks currently pinned by `tenant_id`."""
        return len(self._tenant_block_refs.get(tenant_id, ()))

    def stats(self) -> dict[str, float | int | dict[str, int]]:
        st: dict[str, float | int | dict[str, int]] = {
            "num_blocks": self.num_blocks,
            "used_blocks": len(self.used_ids),
            "free_blocks": len(self.free_ids),
            "cached_blocks": len(self.hash_to_id),
            "kv_utilization": self.kv_utilization,
            "prefix_cache_hits": self.prefix_cache_hits,
            "l2_cache_hits": self.l2_cache_hits,
            "prefix_cache_queries": self.prefix_cache_queries,
            "l1_hit_rate": self.prefix_cache_hits / max(self.prefix_cache_queries, 1),
            "prefix_hit_rate": self.prefix_hit_rate,
            "evictions": self.evictions,
            "tenant_blocks": {t: len(refs) for t, refs in self._tenant_block_refs.items()},
        }
        if self.l2 is not None:
            st.update(self.l2.stats())
        return st

    def _track_tenant_inc(self, tenant_id: str, bid: int) -> None:
        refs = self._tenant_block_refs.setdefault(tenant_id, {})
        refs[bid] = refs.get(bid, 0) + 1

    def _track_tenant_dec(self, tenant_id: str, bid: int) -> None:
        refs = self._tenant_block_refs.get(tenant_id)
        if not refs or bid not in refs:
            return
        if refs[bid] <= 1:
            del refs[bid]
            if not refs:
                del self._tenant_block_refs[tenant_id]
        else:
            refs[bid] -= 1

    def _matches_cached(self, bid: int, chunk: tuple[int, ...], tenant_id: str) -> bool:
        blk = self.blocks[bid]
        if blk.token_ids != chunk:
            return False
        return (not self.tenant_isolation) or (blk.tenant_id == tenant_id)

    def _pop_evictable_free(self) -> int:
        now = time.perf_counter()
        for bid in self.free_ids:
            if self.blocks[bid].pin_until <= now:
                self.free_ids.pop(bid)
                return bid
        bid, _ = self.free_ids.popitem(last=False)
        return bid

    def _alloc_one(self, tenant_id: str = "default", cacheable: bool = True) -> Block:
        bid = self._pop_evictable_free()
        blk = self.blocks[bid]
        assert blk.ref_count == 0
        if blk.prefix_hash != -1:
            self.evictions += 1
            if self.l2 is not None and self.kv_cache is not None and blk.cacheable:
                self.l2.offload(blk.prefix_hash, blk.tenant_id, blk.token_ids, bid, self.kv_cache)
            if self.hash_to_id.get(blk.prefix_hash) == bid:
                del self.hash_to_id[blk.prefix_hash]
        blk.ref_count, blk.prefix_hash, blk.tenant_id, blk.token_ids = 1, -1, tenant_id, ()
        blk.hit_count, blk.pin_until, blk.cacheable = 0, 0.0, cacheable
        self.used_ids.add(bid)
        self._track_tenant_inc(tenant_id, bid)
        return blk

    def _reuse_block(self, bid: int, tenant_id: str = "default") -> Block:
        blk = self.blocks[bid]
        if blk.ref_count == 0:
            self.free_ids.pop(bid)
            self.used_ids.add(bid)
        blk.ref_count += 1
        blk.hit_count += 1
        self._track_tenant_inc(tenant_id, bid)
        return blk

    def estimate_new_blocks(
        self, token_ids: list[int] | tuple[int, ...], tenant_id: str = "default"
    ) -> tuple[int, int]:
        """Estimate (free_blocks_consumed, cached_tokens) across L1 HBM and L2 CPU without mutating state."""
        free_needed, cached, prev_hash, cache_miss = 0, 0, -1, False
        seen_dormant: set[int] = set()
        for start in range(0, len(token_ids), self.block_size):
            chunk = tuple(token_ids[start : start + self.block_size])
            full = len(chunk) == self.block_size
            h = self._hash_block(chunk, prev_hash, tenant_id) if full else -1
            bid = self.hash_to_id.get(h, -1) if (full and not cache_miss) else -1
            if bid != -1 and self._matches_cached(bid, chunk, tenant_id):
                cached += self.block_size
                if self.blocks[bid].ref_count == 0 and bid not in seen_dormant:
                    seen_dormant.add(bid)
                    free_needed += 1
            elif full and not cache_miss and self.l2 is not None and self.l2.has(h, chunk, tenant_id):
                cached += self.block_size
                free_needed += 1  # L2 reload occupies 1 free L1 GPU block
            else:
                cache_miss = True
                free_needed += 1
            prev_hash = h
        return free_needed, cached

    def can_allocate(
        self, tokens_or_len: int | list[int] | tuple[int, ...], tenant_id: str = "default"
    ) -> bool:
        if isinstance(tokens_or_len, int):
            need = (tokens_or_len + self.block_size - 1) // self.block_size
            return self.num_free >= need
        need, _ = self.estimate_new_blocks(tokens_or_len, tenant_id)
        return self.num_free >= need

    def allocate_seq(
        self, token_ids: list[int], tenant_id: str = "default", cacheable: bool = True
    ) -> tuple[list[int], int]:
        """Allocate blocks for a new sequence (L1 HBM -> L2 CPU DMA reload -> Cold); returns (table, cached_toks)."""
        table, prev_hash, cached, cache_miss = [], -1, 0, False
        for start in range(0, len(token_ids), self.block_size):
            chunk = tuple(token_ids[start : start + self.block_size])
            full = len(chunk) == self.block_size
            if full:
                self.prefix_cache_queries += 1
            h = self._hash_block(chunk, prev_hash, tenant_id) if full else -1
            bid = self.hash_to_id.get(h, -1) if (full and not cache_miss) else -1
            if bid != -1 and self._matches_cached(bid, chunk, tenant_id):
                self._reuse_block(bid, tenant_id)
                table.append(bid)
                cached += self.block_size
                self.prefix_cache_hits += 1
            elif full and not cache_miss and self.l2 is not None and self.kv_cache is not None and self.l2.has(h, chunk, tenant_id):
                blk = self._alloc_one(tenant_id, cacheable=True)
                self.l2.load_into(h, blk.block_id, self.kv_cache)
                blk.prefix_hash, blk.tenant_id, blk.token_ids, blk.hit_count = h, tenant_id, chunk, 1
                self.hash_to_id[h] = blk.block_id
                table.append(blk.block_id)
                cached += self.block_size
                self.l2_cache_hits += 1
            else:
                cache_miss = True
                blk = self._alloc_one(tenant_id, cacheable=cacheable)
                if full and cacheable:
                    blk.prefix_hash, blk.tenant_id, blk.token_ids = h, tenant_id, chunk
                    self.hash_to_id[h] = blk.block_id
                table.append(blk.block_id)
            prev_hash = h
        return table, cached

    def append_slot(
        self,
        block_table: list[int],
        token_ids: list[int],
        cache_hash: bool = True,
        tenant_id: str = "default",
    ) -> int:
        """Ensure space for the newly appended token and return its physical slot id."""
        n = len(token_ids)
        if (n - 1) % self.block_size == 0:
            blk = self._alloc_one(tenant_id)
            block_table.append(blk.block_id)
        last_bid = block_table[-1]
        if cache_hash and n % self.block_size == 0:
            chunk = tuple(token_ids[-self.block_size :])
            prev_hash = self.blocks[block_table[-2]].prefix_hash if len(block_table) > 1 else -1
            h = self._hash_block(chunk, prev_hash, tenant_id)
            blk = self.blocks[last_bid]
            blk.prefix_hash, blk.tenant_id, blk.token_ids = h, tenant_id, chunk
            self.hash_to_id[h] = last_bid
        return last_bid * self.block_size + (n - 1) % self.block_size

    def _release_block(self, bid: int, tenant_id: str = "default") -> None:
        blk = self.blocks[bid]
        blk.ref_count -= 1
        self._track_tenant_dec(tenant_id, bid)
        if blk.ref_count == 0:
            self.used_ids.remove(bid)
            self.free_ids[bid] = None
            # Keep warm cacheable prefix blocks at MRU tail; push unhashed or scan-only blocks to LRU head.
            keep_warm = blk.prefix_hash != -1 and blk.cacheable
            self.free_ids.move_to_end(bid, last=keep_warm)

    def trim_seq(self, block_table: list[int], num_tokens: int, tenant_id: str = "default") -> None:
        """Release trailing blocks beyond `num_tokens` (used after speculative rollback)."""
        need = max(1, (num_tokens + self.block_size - 1) // self.block_size)
        while len(block_table) > need:
            self._release_block(block_table.pop(), tenant_id)

    def free_seq(self, block_table: list[int], tenant_id: str = "default") -> None:
        for bid in reversed(block_table):
            self._release_block(bid, tenant_id)
        block_table.clear()


class ThreeStreamKVCache:
    """Three-stream paged latent KV pool: (kv_latent, k_rope, index_k).

    Under IndexShare, only indexer producer layers allocate index_k slots.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        num_blocks: int,
        block_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float16,
        allocate_all_index_k: bool = False,
        kv_dtype: torch.dtype | str = "auto",
    ):
        self.cfg = cfg
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.indexer_map = (
            {i: i for i in range(cfg.num_layers)} if allocate_all_index_k else cfg.indexer_layer_map()
        )
        n_idx = len(self.indexer_map)
        self.is_fp8 = kv_dtype in ("fp8", torch.float8_e4m3fn)
        lat_dtype = torch.float8_e4m3fn if self.is_fp8 else dtype

        self.kv_latent = torch.zeros(
            (cfg.num_layers, num_blocks, block_size, cfg.kv_lora_rank), device=device, dtype=lat_dtype
        )
        self.k_rope = torch.zeros(
            (cfg.num_layers, num_blocks, block_size, cfg.qk_rope_head_dim), device=device, dtype=dtype
        )
        self.index_k = torch.zeros(
            (n_idx, num_blocks, block_size, cfg.index_head_dim), device=device, dtype=lat_dtype
        )
        self.kv_scale = torch.ones((cfg.num_layers, num_blocks, block_size), device=device, dtype=torch.float32) if self.is_fp8 else None
        self.idx_scale = torch.ones((n_idx, num_blocks, block_size), device=device, dtype=torch.float32) if self.is_fp8 else None

    def layer_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        idx_slot = self.indexer_map.get(layer_idx)
        return (
            self.kv_latent[layer_idx],
            self.k_rope[layer_idx],
            self.index_k[idx_slot] if idx_slot is not None else None,
        )

    def layer_scales(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.is_fp8:
            return None, None
        idx_slot = self.indexer_map.get(layer_idx)
        return self.kv_scale[layer_idx], (self.idx_scale[idx_slot] if idx_slot is not None else None)

    def memory_bytes(self) -> int:
        ts = [self.kv_latent, self.k_rope, self.index_k]
        if self.is_fp8:
            ts.extend([self.kv_scale, self.idx_scale])
        return sum(t.numel() * t.element_size() for t in ts)
