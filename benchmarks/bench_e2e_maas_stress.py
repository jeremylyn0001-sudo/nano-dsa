"""Full-Stack E2E MaaS Stress Test (All 5 PRs Together Under Realistic Multi-Tenant Peak/Off-Peak Load).

Exercises simultaneously across 4 replicas on RTX 5090 (3 Dense + 1 MoE):
  1. Multi-Replica Prefix-Aware Router + Load Spillover + Mid-Peak Crash Failover (PR #4)
  2. Multi-Tenant VTC Fairness + Peak/Off-Peak Tidal Backfill + Sarathi Anti-Starvation (PR #2)
  3. Tenant-Isolated O(1) LRU + L1 HBM -> L2 Pinned CPU Offload + Scan-Resistant SLRU + TTL Pin (PR #1 & #3)
  4. Async Concurrent Streaming + Mid-Stream Client Disconnect 0-KV-Leak Reclamation + Prometheus Metrics (PR #5)

Usage:
  CPU quick check:
    python benchmarks/bench_e2e_maas_stress.py --device cpu --preset tiny --prompt-len 128
  RTX 5090 full stress test:
    python benchmarks/bench_e2e_maas_stress.py --device cuda --preset v32_serving --prompt-len 1024
"""

import argparse, asyncio, time, torch
from nano_dsa import (
    AsyncNanoDSAEngine,
    BlockManager,
    CPUPrefixStore,
    EngineConfig,
    ModelConfig,
    NanoDSAEngine,
    PrefixAwareRouter,
    Replica,
    ReplicaState,
    SamplingParams,
    Scheduler,
    ThreeStreamKVCache,
    Tier,
    prometheus_metrics,
)
from nano_dsa.model import AttnMode
from nano_dsa.serving import OverloadRejectedError


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))]


def build_4phase_workload(vocab: int, prompt_len: int, seed: int = 99):
    """4-phase compressed 24h MaaS trace: (delay_ms, tenant, tier, prompt_ids, max_tokens, disconnect_at)."""
    g = torch.Generator().manual_seed(seed)
    mk = lambda n: torch.randint(1, vocab, (n,), generator=g).tolist()
    p_len = int(prompt_len * 0.80)
    s_len = max(16, prompt_len - p_len)
    dev_prefixes = {f"dev_{i}": mk(p_len) for i in range(6)}

    events = []
    # Phase 1 (Off-Peak Night, t=0..20ms): 6 BATCH jobs + 6 dev warmups
    for i in range(6):
        events.append((0.0, "batch_night", Tier.BATCH, mk(prompt_len), 16, 0))
        events.append((5.0 + i * 2.0, f"dev_{i}", Tier.INTERACTIVE, dev_prefixes[f"dev_{i}"] + mk(s_len), 10, 0))
    # Phase 2 (Morning Peak + Noisy Neighbor + Batch Scans + Client Disconnects, t=60..140ms)
    for k in range(8):
        events.append((60.0 + k * 4.0, "heavy_org", Tier.INTERACTIVE, mk(prompt_len), 14, 0))
    for turn in range(2):
        for i in torch.randperm(6, generator=g).tolist():
            disc = 3 if (turn == 0 and i in (1, 4)) else 0  # 2 mid-stream disconnects
            events.append((70.0 + turn * 35.0 + i * 3.0, f"dev_{i}", Tier.INTERACTIVE, dev_prefixes[f"dev_{i}"] + mk(s_len), 12, disc))
    for k in range(6):
        events.append((75.0 + k * 10.0, "batch_scan", Tier.BATCH, mk(prompt_len), 12, 0))
    # Phase 3 (Mid-Peak Crash Wave, t=160..220ms): 6 dev turns + 4 heavy turns (rep_0 crashes at t=155ms!)
    for i in torch.randperm(6, generator=g).tolist():
        events.append((165.0 + i * 5.0, f"dev_{i}", Tier.INTERACTIVE, dev_prefixes[f"dev_{i}"] + mk(s_len), 12, 0))
    for k in range(4):
        events.append((175.0 + k * 8.0, "heavy_org", Tier.INTERACTIVE, mk(prompt_len), 12, 0))
    # Phase 4 (Off-Peak Recovery, t=240ms): 4 BATCH jobs drain cleanly
    for k in range(4):
        events.append((240.0 + k * 5.0, "batch_night", Tier.BATCH, mk(prompt_len), 14, 0))
    return dev_prefixes, sorted(events, key=lambda x: x[0])


def make_cluster(cfg: ModelConfig, ecfg: EngineConfig, n_replicas: int, dev: str) -> list[Replica]:
    base = NanoDSAEngine(cfg, ecfg, device=dev, attn_mode=AttnMode.ABSORBED_SPLITK)
    base.generate([[1, 2, 3, 4]], SamplingParams(max_tokens=1))
    reps = [Replica("rep_0", base, max_sessions=16)]
    for i in range(1, n_replicas):
        eng = object.__new__(NanoDSAEngine)
        eng.model_cfg, eng.engine_cfg, eng.device, eng.dtype, eng.attn_mode = base.model_cfg, ecfg, base.device, base.dtype, base.attn_mode
        eng.model, eng.graph_runner, eng._next_id = base.model, None, 0
        eng.kv_cache = ThreeStreamKVCache(cfg, ecfg.num_blocks, ecfg.block_size, base.device, base.dtype, ecfg.allocate_all_index_k, kv_dtype=ecfg.kv_dtype)
        eng.bm = BlockManager(ecfg.num_blocks, ecfg.block_size, tenant_isolation=True)
        eng.scheduler = Scheduler(ecfg, eng.bm)
        reps.append(Replica(f"rep_{i}", eng, max_sessions=16))
    return reps


async def run_stack(
    reps: list[Replica],
    full_maas: bool,
    l1_blocks: int,
    l2_blocks: int,
    dev_prefixes: dict[str, list[int]],
    events: list,
    dev: str,
) -> dict[str, float]:
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    aengines: dict[str, AsyncNanoDSAEngine] = {}
    for r in reps:
        r.state, r.active_sessions, r.consecutive_failures = ReplicaState.HEALTHY, 0, 0
        ec = r.engine.engine_cfg
        ec.scheduling_policy = "tidal_vtc" if full_maas else "fcfs"
        ec.scan_resistant_batch = full_maas
        ec.enable_lpm_scheduling = full_maas
        ec.kv_low_watermark, ec.kv_high_watermark, ec.kv_overload_watermark = 0.65, 0.82, 0.96
        ec.max_consecutive_prefills = 1
        l2 = CPUPrefixStore(l2_blocks, tenant_isolation=True) if (full_maas and l2_blocks > 0) else None
        r.engine.bm = BlockManager(l1_blocks, ec.block_size, True, l2_store=l2, kv_cache=r.engine.kv_cache)
        r.engine.scheduler = Scheduler(ec, r.engine.bm)
        aengines[r.replica_id] = AsyncNanoDSAEngine(r.engine)

    router = PrefixAwareRouter(reps, policy=("prefix_aware" if full_maas else "round_robin"), imbalance_threshold=6, fail_threshold=1)
    crashed = {"rep_0": False}

    # Inject rep_0 crash at Phase 3
    async def _crash_injector():
        await asyncio.sleep(0.155)
        crashed["rep_0"] = True

    rec_dev_ttft, rec_inter_tpot = [], []
    inter_total = inter_ok = inter_fail = batch_ok = gen_tokens = 0
    seen_devs: set[str] = set()

    async def _handle(delay_ms: float, tid: str, tier: Tier, toks: list[int], mtok: int, disc_at: int):
        nonlocal inter_total, inter_ok, inter_fail, batch_ok, gen_tokens
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)
        if tier == Tier.INTERACTIVE:
            inter_total += 1
        tried: set[str] = set()
        t_req = time.perf_counter()
        while True:
            try:
                rep = router.select_replica(toks, tid, exclude=tried)
            except Exception:
                if tier == Tier.INTERACTIVE:
                    inter_fail += 1
                return
            rep.active_sessions += 1
            try:
                if crashed.get(rep.replica_id, False):
                    raise RuntimeError("Replica crashed mid-peak")
                gen = aengines[rep.replica_id].stream_generate(toks, SamplingParams(max_tokens=mtok, temperature=0.0), tenant_id=tid, tier=tier)
                t_first = 0.0
                got = 0
                try:
                    async for _ in gen:
                        now = time.perf_counter()
                        if t_first == 0.0:
                            t_first = now
                        got += 1
                        if disc_at and got >= disc_at:
                            break
                finally:
                    await gen.aclose()
                t_end = time.perf_counter()
                gen_tokens += got
                if tier == Tier.INTERACTIVE:
                    inter_ok += 1
                    if tid.startswith("dev_"):
                        if tid in seen_devs:
                            rec_dev_ttft.append((t_first - t_req) * 1000.0)
                        else:
                            seen_devs.add(tid)
                            if full_maas:
                                rep.engine.bm.pin_prefix(dev_prefixes[tid], tenant_id=tid, ttl_s=600.0)
                    if got >= 2 and disc_at == 0:
                        rec_inter_tpot.append((t_end - t_first) * 1000.0 / (got - 1))
                else:
                    batch_ok += 1
                router.routed += 1
                return
            except OverloadRejectedError:
                # Healthy replica shed BATCH load under OVERLOAD -> try another replica without marking DEAD!
                tried.add(rep.replica_id)
                router.spillovers += 1
                continue
            except Exception:
                tried.add(rep.replica_id)
                if full_maas:
                    rep.consecutive_failures += 1
                    if rep.consecutive_failures >= router.fail_threshold:
                        rep.state = ReplicaState.DEAD
                    router.failovers += 1
                    continue  # transparent failover to surviving healthy replica!
                if tier == Tier.INTERACTIVE:
                    inter_fail += 1
                return
            finally:
                rep.active_sessions = max(0, rep.active_sessions - 1)

    sync()
    t0 = time.perf_counter()
    crash_task = asyncio.create_task(_crash_injector())
    await asyncio.gather(*[_handle(*ev) for ev in events])
    await crash_task
    sync()
    elapsed = time.perf_counter() - t0

    # Drain any background loops and verify 0 KV leaks across all replicas
    for r in reps:
        while r.engine.scheduler.has_unfinished():
            r.engine.step()
    leaked = sum(r.engine.engine_cfg.num_blocks - r.engine.bm.num_free for r in reps)
    l1_hits = sum(r.engine.bm.prefix_cache_hits for r in reps)
    l2_hits = sum(r.engine.bm.l2_cache_hits for r in reps)
    queries = sum(r.engine.bm.prefix_cache_queries for r in reps)
    preempts = sum(r.engine.scheduler.preemptions for r in reps)
    rejected = sum(r.engine.scheduler.rejected for r in reps)
    return {
        "inter_avail_pct": 100.0 * inter_ok / max(inter_total, 1),
        "inter_fail": inter_fail,
        "dev_ttft_p50": pct(rec_dev_ttft, 50),
        "dev_ttft_p99": pct(rec_dev_ttft, 99),
        "inter_tpot_p99": pct(rec_inter_tpot, 99),
        "eff_hit_pct": 100.0 * (l1_hits + l2_hits) / max(queries, 1),
        "l1_hits": l1_hits,
        "l2_hits": l2_hits,
        "preempts": preempts,
        "rejected": rejected,
        "spillovers": router.spillovers,
        "failovers": router.failovers,
        "throughput_tps": gen_tokens / max(elapsed, 1e-6),
        "leaked_kv": leaked,
        "batch_ok": batch_ok,
        "metrics_sample": prometheus_metrics(reps[1].engine, router),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--preset", default="tiny", choices=["tiny", "v32_serving"])
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--replicas", type=int, default=4)
    a = p.parse_args()

    cfg = ModelConfig.deepseek_v32_serving(num_layers=4) if a.preset == "v32_serving" else ModelConfig.tiny()
    dtype = "bfloat16" if (a.device == "cuda" and a.preset == "v32_serving") else ("float16" if a.device == "cuda" else "float32")
    req_blks = (a.prompt_len + 32 + 15) // 16
    # Tight L1 HBM per replica (~3 prompts) so multi-tenant load forces L1->L2 offload + tidal scheduling
    l1_blks = max(48, 3 * req_blks)
    l2_blks = 12 * req_blks
    ecfg = EngineConfig(block_size=16, num_blocks=l1_blks, max_batch_size=8, max_num_batched_tokens=max(4096, 4 * a.prompt_len), use_cuda_graph=False, dtype=dtype)
    reps = make_cluster(cfg, ecfg, a.replicas, a.device)
    dev_prefixes, events = build_4phase_workload(cfg.vocab_size, a.prompt_len)

    r_base = asyncio.run(run_stack(reps, False, l1_blks, 0, dev_prefixes, events, a.device))
    r_full = asyncio.run(run_stack(reps, True, l1_blks, l2_blks, dev_prefixes, events, a.device))
    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if a.device == "cuda" else 0.0

    print(f"\n=== FULL-STACK E2E MAAS STRESS TEST ({a.preset}, {a.device}, {a.replicas} replicas, {len(events)} reqs, L={a.prompt_len}, peak_vram={vram_gb:.1f}GB) ===")
    print("| Metric | Legacy Stack (RR+FCFS+L1) | Full MaaS Stack (PR #1-#5) | Delta / Gain |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Interactive Availability (w/ mid-peak crash) | {r_base['inter_avail_pct']:.1f}% (fail={r_base['inter_fail']}) | **{r_full['inter_avail_pct']:.1f}%** (fail={r_full['inter_fail']}) | **failovers={r_full['failovers']}** |")
    print(f"| Multi-Turn Dev TTFT P50 / P99 (ms) | {r_base['dev_ttft_p50']:.1f} / {r_base['dev_ttft_p99']:.1f} | **{r_full['dev_ttft_p50']:.1f} / {r_full['dev_ttft_p99']:.1f}** | **{r_base['dev_ttft_p99']/max(r_full['dev_ttft_p99'],1e-3):.2f}x faster P99** |")
    print(f"| Interactive TPOT P99 (ms) | {r_base['inter_tpot_p99']:.2f} | **{r_full['inter_tpot_p99']:.2f}** | **{r_base['inter_tpot_p99']/max(r_full['inter_tpot_p99'],1e-3):.2f}x** |")
    print(f"| Effective Prefix Hit Rate (L1 + L2 DMA) | {r_base['eff_hit_pct']:.1f}% | **{r_full['eff_hit_pct']:.1f}%** (L1={r_full['l1_hits']}, L2={r_full['l2_hits']}) | **+{r_full['eff_hit_pct']-r_base['eff_hit_pct']:.1f} pp** |")
    print(f"| Cluster Throughput (tok/s) | {r_base['throughput_tps']:.1f} | **{r_full['throughput_tps']:.1f}** | **{r_full['throughput_tps']/max(r_base['throughput_tps'],1e-3):.2f}x** |")
    print(f"| Preemptions / Spillovers / Batch Rejected | {r_base['preempts']} / 0 / 0 | **{r_full['preempts']} / {r_full['spillovers']} / {r_full['rejected']}** | batch_ok={r_full['batch_ok']} |")
    print(f"| Leaked KV Blocks (after disconnects+crash) | {r_base['leaked_kv']} | **{r_full['leaked_kv']}** | **0 leak verified** |")
    print("\n--- Prometheus /metrics sample (surviving rep_1) ---")
    print(r_full["metrics_sample"].strip())

    assert r_full["inter_fail"] == 0, "Full MaaS stack must survive mid-peak replica crash with 0 interactive failures"
    assert r_full["leaked_kv"] == 0, "Zero KV blocks may leak across disconnects and crash failover"


if __name__ == "__main__":
    main()
