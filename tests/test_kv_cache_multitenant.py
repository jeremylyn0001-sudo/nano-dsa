"""Unit tests for tenant-isolated O(1) LRU Prefix Cache & KV telemetry (PR #1).

Run with: pytest -v tests/test_kv_cache_multitenant.py
"""

import torch

from nano_dsa import BlockManager, EngineConfig, ModelConfig, NanoDSAEngine, SamplingParams
from nano_dsa.model import AttnMode


def test_tenant_prefix_isolation_and_intratenant_sharing():
    """Identical prompts across tenants must not share KV blocks; same-tenant sessions must share."""
    bm = BlockManager(num_blocks=16, block_size=4, tenant_isolation=True)
    shared_sys = [10, 20, 30, 40, 50, 60, 70, 80]

    t_a1, c_a1 = bm.allocate_seq(shared_sys + [1, 2], tenant_id="org_alpha")
    t_b1, c_b1 = bm.allocate_seq(shared_sys + [1, 2], tenant_id="org_beta")
    t_a2, c_a2 = bm.allocate_seq(shared_sys + [3, 4], tenant_id="org_alpha")

    assert c_a1 == 0
    assert c_b1 == 0, "Different tenant must not hit org_alpha's cached prefix"
    assert set(t_a1).isdisjoint(set(t_b1)), "Physical blocks must be strictly isolated across tenants"

    assert c_a2 == 8, "Same tenant concurrent session must reuse full cached prefix"
    assert t_a2[:2] == t_a1[:2] and t_a2[2] != t_a1[2]
    assert bm.blocks[t_a1[0]].ref_count == 2
    assert bm.tenant_active_blocks("org_alpha") == 4  # 2 shared + 2 private tails
    assert bm.tenant_active_blocks("org_beta") == 3

    # Distinct prefix keys per tenant for downstream Prefix-Aware Router
    assert bm.prefix_key(shared_sys, "org_alpha", max_blocks=2) != bm.prefix_key(shared_sys, "org_beta", max_blocks=2)

    bm.free_seq(t_a1, "org_alpha")
    assert bm.blocks[t_a2[0]].ref_count == 1
    assert bm.tenant_active_blocks("org_alpha") == 3

    bm.free_seq(t_a2, "org_alpha")
    bm.free_seq(t_b1, "org_beta")
    assert bm.num_free == 16
    assert bm.tenant_active_blocks("org_alpha") == 0
    assert bm.tenant_active_blocks("org_beta") == 0


def test_lru_eviction_recycles_unhashed_first_then_coldest_prefix():
    """Unhashed tail blocks must be recycled before evicting warm cached prefix blocks (vLLM style)."""
    bm = BlockManager(num_blocks=4, block_size=4, tenant_isolation=True)

    # Sequence 1: 1 full hashed block (b0) + 1 partial unhashed tail (b1)
    t1, _ = bm.allocate_seq([1, 2, 3, 4, 5], tenant_id="t1")
    # Sequence 2: 1 full hashed block (b2) + 1 partial unhashed tail (b3)
    t2, _ = bm.allocate_seq([11, 12, 13, 14, 15], tenant_id="t1")
    b_prefix1, b_tail1 = t1
    b_prefix2, b_tail2 = t2

    # Free seq1 first (b_prefix1 older than b_prefix2), then seq2.
    # Unhashed tails (b_tail1, b_tail2) are pushed to LRU head; hashed prefixes stay at MRU tail.
    bm.free_seq(t1, "t1")
    bm.free_seq(t2, "t1")
    assert bm.num_free == 4

    # Allocate 2 new unhashed/fresh blocks -> must consume b_tail1 & b_tail2, keeping both prefixes intact!
    t3, c3 = bm.allocate_seq([21, 22, 23, 24, 25], tenant_id="t1")
    assert c3 == 0
    assert set(t3) == {b_tail1, b_tail2}
    assert bm.evictions == 0

    # Resurrect prefix1 -> makes prefix1 MRU, leaving prefix2 as coldest cached block
    t4, c4 = bm.allocate_seq([1, 2, 3, 4], tenant_id="t1")
    assert c4 == 4 and t4 == [b_prefix1]
    bm.free_seq(t4, "t1")  # prefix1 moves to MRU tail behind prefix2

    # Allocate 1 more block -> must evict prefix2 (LRU), NOT prefix1!
    t5, c5 = bm.allocate_seq([31, 32], tenant_id="t1")
    assert c5 == 0 and t5 == [b_prefix2]
    assert bm.evictions == 1

    # prefix1 must still be cached and hit!
    t6, c6 = bm.allocate_seq([1, 2, 3, 4], tenant_id="t1")
    assert c6 == 4 and t6 == [b_prefix1]

    bm.free_seq(t3, "t1")
    bm.free_seq(t5, "t1")
    bm.free_seq(t6, "t1")
    assert bm.num_free == 4


def test_prefix_aware_can_allocate_pinned_vs_dormant_blocks():
    """Verify exact free-block accounting for both pinned (ref_count>0) and dormant (ref_count==0) hits."""
    bm = BlockManager(num_blocks=5, block_size=4, tenant_isolation=True)
    prefix = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 blocks

    # Case A: Pinned prefix (ref_count == 1). 3 blocks used (2 prefix + 1 tail), only 2 free blocks left.
    t1, _ = bm.allocate_seq(prefix + [9], tenant_id="org_a")
    assert bm.num_free == 2

    # Second concurrent session needs 3 logical blocks total, but 2 are pinned -> only 1 free block needed!
    p2 = prefix + [99]
    assert not bm.can_allocate(len(p2)), "Legacy length-only check falsely rejects"
    need, cached = bm.estimate_new_blocks(p2, "org_a")
    assert (need, cached) == (1, 8)
    assert bm.can_allocate(p2, "org_a")
    t2, c2 = bm.allocate_seq(p2, "org_a")
    assert c2 == 8 and bm.num_free == 1

    # Third session from same tenant also fits into the last 1 free block!
    p3 = prefix + [88]
    assert bm.can_allocate(p3, "org_a")
    t3, c3 = bm.allocate_seq(p3, "org_a")
    assert c3 == 8 and bm.num_free == 0

    bm.free_seq(t1, "org_a")
    bm.free_seq(t2, "org_a")
    bm.free_seq(t3, "org_a")
    assert bm.num_free == 5

    # Case B: Dormant prefix (ref_count == 0, sitting in free_ids).
    # Pin 3 unrelated blocks so only 2 free blocks remain (the 2 dormant prefix blocks).
    other, _ = bm.allocate_seq([90, 91, 92, 93, 94, 95, 96, 97, 98], tenant_id="org_b")
    assert bm.num_free == 2
    # p2 needs 2 dormant prefix blocks (pulled out of free_ids) + 1 new tail = 3 free slots -> must return False!
    need_b, cached_b = bm.estimate_new_blocks(p2, "org_a")
    assert (need_b, cached_b) == (3, 8)
    assert not bm.can_allocate(p2, "org_a"), "Must not overcommit dormant cached blocks"

    # Exact 2-block prefix-only prompt needs 2 free slots -> fits cleanly!
    assert bm.can_allocate(prefix, "org_a")
    t4, c4 = bm.allocate_seq(prefix, "org_a")
    assert c4 == 8 and bm.num_free == 0

    bm.free_seq(other, "org_b")
    bm.free_seq(t4, "org_a")
    assert bm.num_free == 5


def test_engine_multitenant_prefix_isolation_and_telemetry_e2e():
    """End-to-end NanoDSAEngine test with multi-tenant concurrent requests and tight KV pool."""
    torch.manual_seed(7)
    cfg = ModelConfig.tiny()
    # Tight KV pool: only 8 blocks total (64 tokens), while 3 concurrent prompts have 26 tokens each (78 > 64).
    # With prefix-aware admission for org_a, two concurrent sessions of org_a share 2 prefix blocks (16 tokens)
    # and run concurrently without deadlocking.
    ecfg = EngineConfig(
        block_size=8,
        num_blocks=8,
        max_batch_size=8,
        use_cuda_graph=False,
        dtype="float32",
        tenant_isolation=True,
    )
    engine = NanoDSAEngine(cfg, ecfg, device="cpu", attn_mode=AttnMode.ABSORBED_SPLITK)

    sys_prompt = list(range(1, 17))  # 2 full blocks (16 tokens)
    prompts = [
        sys_prompt + [20, 21, 22],  # org_a session 1
        sys_prompt + [30, 31, 32],  # org_a session 2 (must hit org_a's 16-token prefix)
        sys_prompt + [20, 21, 22],  # org_b session 1 (must NOT hit org_a's cache, same greedy output)
    ]
    tenants = ["org_a", "org_a", "org_b"]

    outs = engine.generate(prompts, SamplingParams(max_tokens=4, temperature=0.0), tenant_ids=tenants)
    assert len(outs) == 3
    assert outs[0] == outs[2], "Tenant isolation must preserve exact greedy output parity"

    st = engine.bm.stats()
    assert st["free_blocks"] == ecfg.num_blocks
    assert st["used_blocks"] == 0
    assert st["tenant_blocks"] == {}
    assert st["prefix_cache_hits"] >= 2, "org_a session 2 must hit both prefix blocks"
    assert st["prefix_hit_rate"] > 0.0
