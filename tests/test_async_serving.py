"""Unit tests for Async Streaming, Disconnect KV Reclamation & Load-Aware Spec Harness (PR #5).

Run with: pytest -v tests/test_async_serving.py
"""

import asyncio
import torch

from nano_dsa import (
    AsyncNanoDSAEngine,
    EngineConfig,
    LoadAwareSpecHarness,
    ModelConfig,
    NanoDSAEngine,
    PrefixAwareRouter,
    Replica,
    SamplingParams,
    prometheus_metrics,
)
from nano_dsa.model import AttnMode


def _make_engine():
    torch.manual_seed(29)
    cfg = ModelConfig.tiny()
    ecfg = EngineConfig(block_size=8, num_blocks=32, max_batch_size=8, use_cuda_graph=False, dtype="float32")
    return NanoDSAEngine(cfg, ecfg, device="cpu", attn_mode=AttnMode.ABSORBED_SPLITK)


def test_async_streaming_and_client_disconnect_reclaims_kv():
    """Mid-stream disconnect must immediately free KV blocks without corrupting concurrent streams."""
    eng = _make_engine()
    p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    p2 = [1, 2, 3, 4, 5, 6, 7, 8, 15, 16]
    ref_p2 = eng.generate([p2], SamplingParams(max_tokens=6, temperature=0.0))[0]

    aeng = AsyncNanoDSAEngine(eng)

    async def _run():
        async def _disconnect_early():
            got = []
            gen = aeng.stream_generate(p1, SamplingParams(max_tokens=10, temperature=0.0), tenant_id="t_abort")
            try:
                async for tok in gen:
                    got.append(tok)
                    if len(got) == 2:
                        break
            finally:
                await gen.aclose()
            return got

        got_early, out_p2 = await asyncio.gather(
            _disconnect_early(),
            aeng.generate_one(p2, SamplingParams(max_tokens=6, temperature=0.0), tenant_id="t_ok"),
        )
        return got_early, out_p2

    got_early, out_p2 = asyncio.run(_run())
    assert len(got_early) == 2
    assert out_p2 == ref_p2, "Concurrent normal stream must match deterministic greedy output"
    assert eng.bm.num_free == eng.engine_cfg.num_blocks, "0 KV blocks may leak after client disconnect"
    assert not eng.scheduler.has_unfinished()


def test_load_aware_spec_harness_switches_offpeak_vs_peak():
    """Off-Peak (B=1) uses lossless speculative decode; Peak (B=4) switches to continuous batching."""
    eng = _make_engine()
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ref = eng.generate([prompt], SamplingParams(max_tokens=6, temperature=0.0))[0]
    oracle = lambda ids, k: ref[len(ids) : len(ids) + k]

    aeng = AsyncNanoDSAEngine(eng)
    harness = LoadAwareSpecHarness(aeng, draft_fn=oracle, num_spec=3, spec_max_concurrency=1)

    async def _run():
        # Off-peak single interactive user -> speculative path
        out_off, mode_off = await harness.generate(prompt, max_tokens=6, tenant_id="solo", active_hint=1)
        # Peak concurrent burst (4 users) -> continuous batching path
        peak_res = await asyncio.gather(
            *[harness.generate(prompt + [i], max_tokens=4, tenant_id=f"u{i}", active_hint=4) for i in range(4)]
        )
        return out_off, mode_off, peak_res

    out_off, mode_off, peak_res = asyncio.run(_run())
    assert mode_off == "speculative" and out_off == ref
    assert all(m == "continuous_batch" for _, m in peak_res)
    assert harness.spec_calls == 1 and harness.batch_calls == 4
    assert eng.bm.num_free == eng.engine_cfg.num_blocks


def test_prometheus_metrics_exposition():
    eng = _make_engine()
    router = PrefixAwareRouter([Replica("r0", eng)])
    txt = prometheus_metrics(eng, router)
    assert "nano_dsa_kv_utilization" in txt
    assert "nano_dsa_prefix_hit_rate" in txt
    assert "nano_dsa_router_failovers_total" in txt
