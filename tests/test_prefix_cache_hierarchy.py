"""Unit tests for Hierarchical Prefix Cache (L1 HBM + L2 CPU Offload, Scan-Resistant, TTL Pin, LPM) (PR #3).

Run with: pytest -v tests/test_prefix_cache_hierarchy.py
"""

import torch

from nano_dsa import (
    BlockManager,
    CPUPrefixStore,
    EngineConfig,
    ModelConfig,
    NanoDSAEngine,
    SamplingParams,
    Tier,
)
from nano_dsa.model import AttnMode


def test_scan_resistant_batch_and_ttl_pinning():
    """One-shot BATCH scans and unpinned traffic must not evict hot / TTL-pinned INTERACTIVE prefixes."""
    bm = BlockManager(num_blocks=6, block_size=4, tenant_isolation=True)
    hot_sys = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 blocks

    # Interactive tenant warms & pins its 2-block system prompt (Claude Code / Anthropic TTL style)
    t_hot, _ = bm.allocate_seq(hot_sys + [9], tenant_id="dev_org", cacheable=True)
    assert bm.pin_prefix(hot_sys, tenant_id="dev_org", ttl_s=60.0) == 2
    bm.free_seq(t_hot, "dev_org")

    # Flood 12 one-shot BATCH requests through the 6-block pool -> scan-resistant + TTL pin keeps hot_sys intact!
    for k in range(12):
        toks = [100 + k * 8 + j for j in range(12)]  # 3 blocks each
        tb, _ = bm.allocate_seq(toks, tenant_id="batch_job", cacheable=False)
        bm.free_seq(tb, "batch_job")

    # dev_org returns -> must still get 100% L1 hit on both pinned prefix blocks!
    t_again, cached = bm.allocate_seq(hot_sys + [99], tenant_id="dev_org", cacheable=True)
    assert cached == 8
    bm.free_seq(t_again, "dev_org")
    assert bm.num_free == 6


def test_l1_to_l2_cpu_offload_and_bit_exact_reload_e2e():
    """Evicting tenant A from tight L1 HBM offloads to L2 CPU; reload must skip prefill with bit-exact output."""
    torch.manual_seed(13)
    cfg = ModelConfig.tiny()
    # Tight L1 pool: 4 blocks (32 tokens) -> only fits 1 tenant's 20-token prompt at a time!
    ecfg = EngineConfig(
        block_size=8, num_blocks=4, max_batch_size=4, use_cuda_graph=False,
        dtype="float32", tenant_isolation=True, l2_cpu_blocks=16,
    )
    eng = NanoDSAEngine(cfg, ecfg, device="cpu", attn_mode=AttnMode.ABSORBED_SPLITK)
    sp = SamplingParams(max_tokens=4, temperature=0.0)

    p_a1 = list(range(1, 17)) + [50, 51, 52]   # 2 full prefix blocks (16 tok) + 3-tok tail
    p_a2 = list(range(1, 17)) + [60, 61, 62]   # shares same 16-tok prefix
    p_b = list(range(80, 108))                 # 4 blocks -> forces complete L1 eviction of tenant_a!

    # Cold reference for p_a2
    out_ref = eng.generate([p_a2], sp, tenant_ids=["ref_cold"])[0]

    # Reset L1 + L2 cleanly
    eng.bm = eng.scheduler.bm = BlockManager(4, 8, True, CPUPrefixStore(16, True), eng.kv_cache)

    # 1. tenant_a warms L1
    eng.generate([p_a1], sp, tenant_ids=["tenant_a"])
    # 2. tenant_b occupies all 4 L1 blocks -> evicts tenant_a's 2 prefix blocks to L2 CPU!
    eng.generate([p_b], sp, tenant_ids=["tenant_b"])
    assert eng.bm.l2.offloads >= 2

    # 3. tenant_a returns with p_a2 -> must reload 2 prefix blocks from L2 CPU & match cold reference exactly!
    s_a2 = eng.add_request(p_a2, sp, tenant_id="tenant_a", tier=Tier.INTERACTIVE)
    while eng.scheduler.has_unfinished():
        eng.step()
    assert s_a2.num_cached == 16
    assert s_a2.token_ids == out_ref, "L2 CPU reload must produce bit-identical greedy output"
    st = eng.bm.stats()
    assert st["l2_cache_hits"] == 2 and st["l2_hits"] == 2 and st["free_blocks"] == 4


def test_lpm_scheduling_prefers_warm_prefix_within_fairness_bucket():
    """SGLang LPM tie-breaking prioritizes waiting requests with longer warm prefix matches."""
    torch.manual_seed(17)
    cfg = ModelConfig.tiny()
    ecfg = EngineConfig(
        block_size=8, num_blocks=16, max_batch_size=1, max_num_batched_tokens=64,
        use_cuda_graph=False, dtype="float32", enable_lpm_scheduling=True,
    )
    eng = NanoDSAEngine(cfg, ecfg, device="cpu", attn_mode=AttnMode.ABSORBED_SPLITK)
    warm_prefix = list(range(1, 17))

    # Warm prefix in L1 for tenant_w, then enqueue a cold request and a warm-prefix request from the same tenant
    eng.generate([warm_prefix + [20]], SamplingParams(max_tokens=1), tenant_ids=["tenant_w"])
    s_cold = eng.add_request(list(range(100, 120)), SamplingParams(max_tokens=1), tenant_id="tenant_w")
    s_warm = eng.add_request(warm_prefix + [21, 22, 23], SamplingParams(max_tokens=1), tenant_id="tenant_w")
    assert s_cold is not None and s_warm is not None

    seqs, is_pre = eng.scheduler.schedule()
    assert is_pre and seqs == [s_warm], "LPM tie-breaking must schedule warm-prefix request ahead of cold request"
    eng.abort_request(s_cold.seq_id)
    eng.abort_request(s_warm.seq_id)
    assert eng.bm.num_free == 16
