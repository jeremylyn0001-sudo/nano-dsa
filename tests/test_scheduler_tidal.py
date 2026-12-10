"""Unit tests for Multi-Tenant VTC + Peak/Off-Peak Tidal Scheduler (PR #2).

Run with: pytest -v tests/test_scheduler_tidal.py
"""

import torch

from nano_dsa import (
    BlockManager,
    EngineConfig,
    ModelConfig,
    NanoDSAEngine,
    SamplingParams,
    Scheduler,
    Sequence,
    TideMode,
    Tier,
)
from nano_dsa.model import AttnMode


def _seq(sid: int, toks: list[int], tenant: str = "t0", tier: Tier = Tier.INTERACTIVE, max_tok: int = 8, weight: float = 1.0):
    return Sequence(sid, list(toks), SamplingParams(max_tokens=max_tok), tenant_id=tenant, tier=tier, weight=weight)


def test_vtc_multi_tenant_fairness_and_counter_lift():
    """Light tenant must not starve behind a heavy tenant; idle tenant rejoining gets Counter Lift."""
    bm = BlockManager(num_blocks=64, block_size=4)
    cfg = EngineConfig(block_size=4, num_blocks=64, max_batch_size=1, max_num_batched_tokens=64, scheduling_policy="tidal_vtc")
    sch = Scheduler(cfg, bm)

    # Heavy tenant floods 4 requests, light tenant sends 2 requests
    for i in range(4):
        sch.add(_seq(i, [1, 2, 3, 4], tenant="heavy"))
    for i in range(4, 6):
        sch.add(_seq(i, [5, 6, 7, 8], tenant="light"))

    order = []
    for _ in range(4):
        seqs, is_pre = sch.schedule()
        assert is_pre and len(seqs) == 1
        s = seqs[0]
        order.append(s.tenant_id)
        sch.charge_prefill(s, len(s.token_ids))
        sch.running.remove(s)
        bm.free_seq(s.block_table, s.tenant_id)

    # First 4 admissions must alternate fairly (2 heavy, 2 light), NOT 4 heavy first!
    assert order.count("light") == 2 and order.count("heavy") == 2

    # Idle newcomer joins after heavy/light already accrued VTC -> Counter Lift prevents monopoly
    sch.add(_seq(99, [9, 10, 11, 12], tenant="latecomer"))
    min_active = min(sch.vtc["heavy"], sch.vtc["light"])
    assert sch.vtc["latecomer"] >= min_active


def test_tidal_offpeak_backfill_and_batch_first_preemption():
    """OFF_PEAK backfills BATCH; under KV pressure, BATCH is paused and preempted before INTERACTIVE."""
    bm = BlockManager(num_blocks=6, block_size=4)
    cfg = EngineConfig(
        block_size=4, num_blocks=6, max_batch_size=4, max_num_batched_tokens=64,
        scheduling_policy="tidal_vtc", kv_low_watermark=0.50, kv_high_watermark=0.80,
    )
    sch = Scheduler(cfg, bm)

    # Off-peak: BATCH backfills immediately
    b1 = _seq(0, [1, 2, 3, 4], tenant="batch_a", tier=Tier.BATCH)
    b2 = _seq(1, [5, 6, 7, 8], tenant="batch_b", tier=Tier.BATCH)
    assert sch.add(b1) and sch.add(b2)
    seqs, is_pre = sch.schedule()
    assert is_pre and len(seqs) == 2 and sch.mode == TideMode.OFF_PEAK

    # Peak interactive burst arrives -> switches to PEAK and pauses new BATCH
    i1 = _seq(2, [9, 10, 11, 12, 13, 14, 15, 16], tenant="live_u", tier=Tier.INTERACTIVE)
    b3 = _seq(3, [17, 18, 19, 20], tenant="batch_c", tier=Tier.BATCH)
    sch.add(i1)
    sch.add(b3)
    sch._consec_prefills = 0
    seqs, is_pre = sch.schedule()
    assert is_pre and seqs == [i1] and sch.mode == TideMode.PEAK
    assert b3 in sch.waiting

    # Fill remaining 2 free blocks so decode triggers preemption -> must preempt BATCH, never INTERACTIVE
    i2 = _seq(4, [21, 22, 23, 24, 25, 26, 27, 28], tenant="live_u2", tier=Tier.INTERACTIVE)
    sch.add(i2)
    sch._consec_prefills = 0
    sch.schedule()
    assert bm.num_free == 0

    # Grow i1 onto block boundary so decode needs a fresh block
    i1.token_ids.append(99)
    sch._consec_prefills = cfg.max_consecutive_prefills  # force decode step
    sch.schedule()
    assert i1.preemptions == 0 and i2.preemptions == 0
    assert (b1.preemptions + b2.preemptions) >= 1 and sch.preemptions >= 1


def test_anti_starvation_overload_rejection_and_abort():
    """Sarathi anti-starvation interleaves Decode; OVERLOAD rejects BATCH; abort frees 100% KV."""
    torch.manual_seed(11)
    cfg = ModelConfig.tiny()
    ecfg = EngineConfig(
        block_size=8, num_blocks=16, max_batch_size=2, max_num_batched_tokens=64,
        use_cuda_graph=False, dtype="float32", scheduling_policy="tidal_vtc",
        max_consecutive_prefills=1, max_waiting=2, kv_overload_watermark=0.90,
    )
    eng = NanoDSAEngine(cfg, ecfg, device="cpu", attn_mode=AttnMode.ABSORBED_SPLITK)

    s1 = eng.add_request([1, 2, 3, 4, 5, 6, 7, 8], SamplingParams(max_tokens=4), tenant_id="u1", tier=Tier.INTERACTIVE)
    s2 = eng.add_request([9, 10, 11, 12, 13, 14, 15, 16], SamplingParams(max_tokens=4), tenant_id="u2", tier=Tier.INTERACTIVE)
    assert s1 is not None and s2 is not None
    # Waiting queue reached max_waiting=2 -> BATCH early rejected (Mooncake style), INTERACTIVE still admitted
    b_rej = eng.add_request([20, 21, 22, 23], SamplingParams(max_tokens=4), tenant_id="bg", tier=Tier.BATCH)
    assert b_rej is None and eng.scheduler.rejected == 1

    # Step 1: Prefill s1, s2; then enqueue s3; Step 2 must run Decode (anti-starvation), not Prefill!
    eng.step()
    assert s1.first_token_ts > 0 and s2.first_token_ts > 0
    s3 = eng.add_request([30, 31, 32, 33, 34, 35, 36, 37], SamplingParams(max_tokens=4), tenant_id="u3", tier=Tier.INTERACTIVE)
    assert s3 is not None
    eng.step()
    assert s3 in eng.scheduler.waiting, "Decode must run before back-to-back Prefill (Sarathi anti-starvation)"

    # Abort running & waiting requests -> 0 leaked KV blocks
    assert eng.abort_request(s1.seq_id) and eng.abort_request(s2.seq_id) and eng.abort_request(s3.seq_id)
    assert not eng.scheduler.has_unfinished()
    assert eng.bm.num_free == ecfg.num_blocks


def test_decode_same_step_block_boundary_never_overcommits():
    """Regression: 2 running sequences crossing block boundary with only 1 free block must preempt 1 safely."""
    bm = BlockManager(num_blocks=3, block_size=4)
    cfg = EngineConfig(block_size=4, num_blocks=3, max_batch_size=4, scheduling_policy="fcfs")
    sch = Scheduler(cfg, bm)
    s1 = _seq(0, [1, 2, 3, 4], tenant="t1")
    s2 = _seq(1, [5, 6, 7, 8], tenant="t2")
    sch.add(s1); sch.add(s2)
    sch.schedule()  # allocates 2 blocks -> 1 free block left
    assert bm.num_free == 1
    # Both sequences append 1 token -> both now sit at len=5 ((5-1)%4 == 0) needing 1 new block EACH (2 > 1)!
    s1.token_ids.append(9); s2.token_ids.append(10)
    decode, is_pre = sch.schedule()
    assert not is_pre and len(decode) == 1 and sch.preemptions == 1
    # Appending slot for the surviving sequence must succeed with 0 KeyError!
    bm.append_slot(decode[0].block_table, decode[0].token_ids, tenant_id=decode[0].tenant_id)
    bm.free_seq(decode[0].block_table, decode[0].tenant_id)
    assert bm.num_free == 3
