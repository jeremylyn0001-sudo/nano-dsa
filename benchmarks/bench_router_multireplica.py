"""PR #4 Benchmark: Multi-Replica Tenant Prefix-Aware Routing & Fault Failover (SGLang Router + vLLM-Omni).

Runs 4 independent replicas (separate BlockManager + ThreeStreamKVCache + Scheduler; shared read-only weights
so 4 replicas fit comfortably on a single 32 GB RTX 5090) across multi-tenant multi-turn sessions, comparing:
  1. Round-Robin (fragments prefixes across replicas)
  2. Least-Session (load-balanced, cache-blind)
  3. Prefix-Aware + Load Spillover + Fault Failover

Usage:
  python benchmarks/bench_router_multireplica.py --device cuda --preset v32_serving --prompt-len 2048
"""

import argparse, time, torch
from nano_dsa import (
    BlockManager,
    EngineConfig,
    ModelConfig,
    NanoDSAEngine,
    PrefixAwareRouter,
    Replica,
    SamplingParams,
    Scheduler,
    ThreeStreamKVCache,
)
from nano_dsa.model import AttnMode


def make_cluster(cfg: ModelConfig, ecfg: EngineConfig, n_replicas: int, dev: str) -> list[Replica]:
    base = NanoDSAEngine(cfg, ecfg, device=dev, attn_mode=AttnMode.ABSORBED_SPLITK)
    base.generate([[1, 2, 3, 4]], SamplingParams(max_tokens=1))
    reps = [Replica("rep_0", base)]
    for i in range(1, n_replicas):
        eng = object.__new__(NanoDSAEngine)
        eng.model_cfg, eng.engine_cfg, eng.device, eng.dtype, eng.attn_mode = base.model_cfg, ecfg, base.device, base.dtype, base.attn_mode
        eng.model, eng.graph_runner, eng._next_id = base.model, None, 0
        eng.kv_cache = ThreeStreamKVCache(cfg, ecfg.num_blocks, ecfg.block_size, base.device, base.dtype, ecfg.allocate_all_index_k, kv_dtype=ecfg.kv_dtype)
        eng.bm = BlockManager(ecfg.num_blocks, ecfg.block_size, tenant_isolation=True)
        eng.scheduler = Scheduler(ecfg, eng.bm)
        reps.append(Replica(f"rep_{i}", eng))
    return reps


def reset_cluster(reps: list[Replica]) -> None:
    for r in reps:
        r.active_sessions, r.consecutive_failures = 0, 0
        r.engine.bm = BlockManager(r.engine.engine_cfg.num_blocks, r.engine.engine_cfg.block_size, tenant_isolation=True)
        r.engine.scheduler = Scheduler(r.engine.engine_cfg, r.engine.bm)


def run_policy(reps: list[Replica], policy: str, workload: list[tuple[str, list[int]]], dev: str, inject_fail: bool = False):
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    reset_cluster(reps)
    for r in reps:
        r.state = r.state.HEALTHY
    router = PrefixAwareRouter(reps, policy=policy, imbalance_threshold=4, fail_threshold=1)
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    ttfts, steady, saved, total = [], [], 0, 0
    seen: set[str] = set()
    mid = len(workload) // 2
    orig_add = reps[0].engine.add_request

    try:
        for i, (tid, toks) in enumerate(workload):
            if inject_fail and i == mid:
                reps[0].engine.add_request = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Simulated replica crash"))
            sync()
            t0 = time.perf_counter()
            _, seq = router.route_and_generate(toks, sp, tenant_id=tid)
            sync()
            dt = (time.perf_counter() - t0) * 1000.0
            ttfts.append(dt)
            total += len(toks)
            saved += seq.num_cached
            if tid in seen:
                steady.append(dt)
            else:
                seen.add(tid)
    finally:
        reps[0].engine.add_request = orig_add

    hits = sum(r.engine.bm.prefix_cache_hits for r in reps)
    queries = sum(r.engine.bm.prefix_cache_queries for r in reps)
    return {
        "hit_pct": 100.0 * hits / max(queries, 1),
        "saved_pct": 100.0 * saved / max(total, 1),
        "steady_ttft": sum(steady) / max(len(steady), 1),
        "failovers": router.failovers,
        "dead": router.stats()["dead"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--preset", default="tiny", choices=["tiny", "v32_serving"])
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--tenants", type=int, default=8)
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--prefix-ratio", type=float, default=0.85)
    a = p.parse_args()

    cfg = ModelConfig.deepseek_v32_serving(num_layers=4) if a.preset == "v32_serving" else ModelConfig.tiny()
    dtype = "bfloat16" if (a.device == "cuda" and a.preset == "v32_serving") else ("float16" if a.device == "cuda" else "float32")
    req_blks = (a.prompt_len + 15) // 16
    ecfg = EngineConfig(block_size=16, num_blocks=max(64, 4 * req_blks), max_batch_size=4, max_num_batched_tokens=max(4096, a.prompt_len * 2), use_cuda_graph=False, dtype=dtype)
    reps = make_cluster(cfg, ecfg, a.replicas, a.device)

    g = torch.Generator().manual_seed(31)
    p_len, s_len = int(a.prompt_len * a.prefix_ratio), max(16, a.prompt_len - int(a.prompt_len * a.prefix_ratio))
    prefixes = {f"org_{t}": torch.randint(1, cfg.vocab_size, (p_len,), generator=g).tolist() for t in range(a.tenants)}
    # Shuffle tenant order each round (realistic asynchronous multi-tenant MaaS arrivals)
    wl = []
    for _ in range(a.turns):
        for t in torch.randperm(a.tenants, generator=g).tolist():
            wl.append((f"org_{t}", prefixes[f"org_{t}"] + torch.randint(1, cfg.vocab_size, (s_len,), generator=g).tolist()))

    r_rr = run_policy(reps, "round_robin", wl, a.device)
    r_ls = run_policy(reps, "least_session", wl, a.device)
    r_pa = run_policy(reps, "prefix_aware", wl, a.device)
    r_fo = run_policy(reps, "prefix_aware", wl, a.device, inject_fail=True)

    print(f"\n=== PR #4 Multi-Replica Prefix-Aware Router ({a.preset}, {a.device}, {a.replicas} replicas, {a.tenants}T x {a.turns}turns, L={a.prompt_len}) ===")
    print("| Routing Policy | Global Prefix Hit | Prefill Saved | Steady TTFT (ms) | Speedup vs RR |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for name, r in [
        ("1. Round-Robin (Baseline)", r_rr),
        ("2. Least-Session", r_ls),
        ("3. Prefix-Aware (SGLang/Preble)", r_pa),
        ("4. Prefix-Aware + Mid-Run Crash Failover", r_fo),
    ]:
        print(f"| {name} | **{r['hit_pct']:.1f}%** | **{r['saved_pct']:.1f}%** | **{r['steady_ttft']:.2f}** | **{r_rr['steady_ttft']/max(r['steady_ttft'],1e-6):.2f}x** (failovers={r['failovers']}, dead={r['dead']}) |")


if __name__ == "__main__":
    main()
