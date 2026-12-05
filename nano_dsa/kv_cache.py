from collections import deque
from dataclasses import dataclass, field
import hashlib
import torch

from .config import ModelConfig


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    prefix_hash: int = -1
    token_ids: tuple[int, ...] = field(default_factory=tuple)


class BlockManager:
    """Paged KV block allocator with prefix-cache reuse (nano-vllm style)."""

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_ids: deque[int] = deque(range(num_blocks))
        self.used_ids: set[int] = set()
        self.hash_to_id: dict[int, int] = {}

    @staticmethod
    def _hash_block(token_ids: tuple[int, ...], prev_hash: int = -1) -> int:
        h = hashlib.blake2b(digest_size=8)
        if prev_hash != -1:
            h.update(prev_hash.to_bytes(8, "little", signed=True))
        for t in token_ids:
            h.update(int(t).to_bytes(4, "little", signed=False))
        return int.from_bytes(h.digest(), "little", signed=True)

    @property
    def num_free(self) -> int:
        return len(self.free_ids)

    def _alloc_one(self) -> Block:
        bid = self.free_ids.popleft()
        blk = self.blocks[bid]
        assert blk.ref_count == 0
        if blk.prefix_hash != -1 and self.hash_to_id.get(blk.prefix_hash) == bid:
            del self.hash_to_id[blk.prefix_hash]
        blk.ref_count, blk.prefix_hash, blk.token_ids = 1, -1, ()
        self.used_ids.add(bid)
        return blk

    def _reuse_block(self, bid: int) -> Block:
        blk = self.blocks[bid]
        if blk.ref_count == 0:
            self.free_ids.remove(bid)
            self.used_ids.add(bid)
        blk.ref_count += 1
        return blk

    def can_allocate(self, num_tokens: int) -> bool:
        need = (num_tokens + self.block_size - 1) // self.block_size
        return self.num_free >= need

    def allocate_seq(self, token_ids: list[int]) -> tuple[list[int], int]:
        """Allocate blocks for a new sequence; returns (block_table, num_cached_tokens)."""
        table, prev_hash, cached, cache_miss = [], -1, 0, False
        for start in range(0, len(token_ids), self.block_size):
            chunk = tuple(token_ids[start : start + self.block_size])
            full = len(chunk) == self.block_size
            h = self._hash_block(chunk, prev_hash) if full else -1
            bid = self.hash_to_id.get(h, -1) if (full and not cache_miss) else -1
            if bid != -1 and self.blocks[bid].token_ids == chunk:
                self._reuse_block(bid)
                table.append(bid)
                cached += self.block_size
            else:
                cache_miss = True
                blk = self._alloc_one()
                if full:
                    blk.prefix_hash, blk.token_ids = h, chunk
                    self.hash_to_id[h] = blk.block_id
                table.append(blk.block_id)
            prev_hash = h
        return table, cached

    def append_slot(self, block_table: list[int], token_ids: list[int]) -> int:
        """Ensure space for the newly appended token and return its physical slot id."""
        n = len(token_ids)
        if (n - 1) % self.block_size == 0:
            blk = self._alloc_one()
            block_table.append(blk.block_id)
        last_bid = block_table[-1]
        if n % self.block_size == 0:
            chunk = tuple(token_ids[-self.block_size :])
            prev_hash = self.blocks[block_table[-2]].prefix_hash if len(block_table) > 1 else -1
            h = self._hash_block(chunk, prev_hash)
            blk = self.blocks[last_bid]
            blk.prefix_hash, blk.token_ids = h, chunk
            self.hash_to_id[h] = last_bid
        return last_bid * self.block_size + (n - 1) % self.block_size

    def free_seq(self, block_table: list[int]) -> None:
        for bid in reversed(block_table):
            blk = self.blocks[bid]
            blk.ref_count -= 1
            if blk.ref_count == 0:
                self.used_ids.remove(bid)
                self.free_ids.append(bid)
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
    ):
        self.cfg = cfg
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.indexer_map = (
            {i: i for i in range(cfg.num_layers)} if allocate_all_index_k else cfg.indexer_layer_map()
        )
        n_idx = len(self.indexer_map)

        self.kv_latent = torch.zeros(
            (cfg.num_layers, num_blocks, block_size, cfg.kv_lora_rank), device=device, dtype=dtype
        )
        self.k_rope = torch.zeros(
            (cfg.num_layers, num_blocks, block_size, cfg.qk_rope_head_dim), device=device, dtype=dtype
        )
        self.index_k = torch.zeros(
            (n_idx, num_blocks, block_size, cfg.index_head_dim), device=device, dtype=dtype
        )

    def layer_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        idx_slot = self.indexer_map.get(layer_idx)
        return (
            self.kv_latent[layer_idx],
            self.k_rope[layer_idx],
            self.index_k[idx_slot] if idx_slot is not None else None,
        )

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.kv_latent, self.k_rope, self.index_k))
