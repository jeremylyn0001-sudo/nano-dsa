"""Unit tests for Multi-Replica Prefix-Aware Router, Spillover & Fault Failover (PR #4).

Run with: pytest -v tests/test_router_failover.py
"""

import pytest
import torch

from nano_dsa import (
    CapacityExhaustedError,
    EngineConfig,
    ModelConfig,
    NanoDSAEngine,
    NoHealthyReplicaError,
    PrefixAwareRouter,
    Replica,
    ReplicaState,
    SamplingParams,
)
from nano_dsa.model import AttnMode


def _make_replicas(n: int = 3, max_sessions: int = 8) -> list[Replica]:
    torch.manual_seed(23)
    cfg = ModelConfig.tiny()
    ecfg = EngineConfig(block_size=8, num_blocks=32, max_batch_size=4, use_cuda_graph=False, dtype="float32")
    base = NanoDSAEngine(cfg, ecfg, device="cpu", attn_mode=AttnMode.ABSORBED_SPLITK)
    reps = [Replica("r0", base, max_sessions=max_sessions)]
    for i in range(1, n):
        eng = NanoDSAEngine(cfg, ecfg, device="cpu", attn_mode=AttnMode.ABSORBED_SPLITK)
        eng.model = base.model  # share weights for fast tests; independent KV pools & schedulers
        reps.append(Replica(f"r{i}", eng, max_sessions=max_sessions))
    return reps


def test_prefix_affinity_keeps_tenant_turns_sticky_and_avoids_rr_fragmentation():
    reps = _make_replicas(3)
    router = PrefixAwareRouter(reps, policy="prefix_aware", imbalance_threshold=4)
    sp = SamplingParams(max_tokens=2, temperature=0.0)
    prefix = list(range(1, 17))  # 2 full blocks

    r1, s1 = router.route_and_generate(prefix + [20, 21], sp, tenant_id="org_x")
    r2, s2 = router.route_and_generate(prefix + [30, 31], sp, tenant_id="org_x")
    r3, s3 = router.route_and_generate(prefix + [40, 41], sp, tenant_id="org_x")

    assert r1.replica_id == r2.replica_id == r3.replica_id
    assert s1.num_cached == 0 and s2.num_cached == 16 and s3.num_cached == 16
    assert router.affinity_hits >= 2


def test_load_imbalance_spillover_protects_hot_replica():
    reps = _make_replicas(3)
    router = PrefixAwareRouter(reps, policy="prefix_aware", imbalance_threshold=3)
    prefix = list(range(1, 17))
    r_hot, _ = router.route_and_generate(prefix + [5], SamplingParams(max_tokens=1), tenant_id="hot_org")

    # Simulate hot replica overloaded with active sessions -> must spill over to least-loaded replica
    r_hot.active_sessions = 4
    picked = router.select_replica(prefix + [6], tenant_id="hot_org")
    assert picked.replica_id != r_hot.replica_id
    assert router.spillovers == 1


def test_fault_failover_and_capacity_vs_dead_classification():
    reps = _make_replicas(2, max_sessions=1)
    router = PrefixAwareRouter(reps, policy="least_session", fail_threshold=1)

    # Inject crash into r0 -> router marks r0 DEAD and fails over cleanly to r1
    def _boom(*args, **kwargs):
        raise RuntimeError("EngineCore crashed")

    reps[0].engine.add_request = _boom
    rep, seq = router.route_and_generate([1, 2, 3, 4], SamplingParams(max_tokens=2), tenant_id="u1")
    assert rep.replica_id == "r1"
    assert reps[0].state == ReplicaState.DEAD
    assert router.failovers == 1 and len(seq.token_ids) == 6

    # Distinguish capacity exhaustion from all-dead (vLLM-Omni #10881 routing contract)
    reps[1].active_sessions = 1
    with pytest.raises(CapacityExhaustedError):
        router.select_replica([1, 2, 3, 4], tenant_id="u2")

    router.mark_dead("r1")
    with pytest.raises(NoHealthyReplicaError):
        router.select_replica([1, 2, 3, 4], tenant_id="u2")
