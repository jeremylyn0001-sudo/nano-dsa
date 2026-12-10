"""PR #3 Benchmark: Maximizing MaaS Prefix Cache Utilization (L1 HBM + L2 Pinned CPU + Scan-Resistant + TTL).

Simulates 6 active coding-agent tenants (each sharing an 85% system+repo prefix) competing over a tight
L1 GPU HBM pool (capacity = 3 tenants) interleaved with one-shot BATCH scan requests, comparing:
  1. Plain L1 LRU (baseline: thrashing + Batch scan eviction)
  2. Scan-Resistant SLRU + TTL Pinning (L1 only)
  3. Full Hierarchical Cache (L1 HBM + L2 Pinned CPU DMA Offload + Scan-Resistant + TTL)

Usage:
  python benchmarks/bench_prefix_hierarchy.py --device cuda --preset v32_serving --prompt-len 2048
"""

import argparse, time, torch
from nano_dsa import BlockManager, CPUPrefixStore, EngineConfig, ModelConfig, NanoDSAEngine, SamplingParams, Scheduler, Tier
from nano_dsa.model import AttnMode


def build_trace(tenants: int, rounds: int, prompt_len: int, prefix_ratio: float, vocab: int, seed: int = 21):
    g = torch.Generator().manual_seed(seed)
    p_len = int(prompt_len * prefix_ratio)
    s_len = max(16, prompt_len - p_len)
    mk = lambda n: torch.randint(1, vocab, (n,), generator=g).tolist()
    prefixes = {f"org_{t}": mk(p_len) for t in range(tenants)}
    events = []
    for r in range(rounds):
        for t in range(tenants):
            tid = f"org_{t}"
            events.append((tid, Tier.INTERACTIVE, prefixes[tid] + mk(s_len)))
            # Interleave one-shot BATCH scan every 2 interactive turns (tries to thrash L1 cache!)
            if t % 2 == 1:
                events.append(("batch_scan", Tier.BATCH, mk(prompt_len)))
    return prefixes, events


def run_mode(
    eng: NanoDSAEngine,
    l1_blocks: int,
    l2_blocks: int,
    scan_resistant: bool,
    pin_top_k: int,
    prefixes: dict[str, list[int]],
    events: list,
    dev: str,
) -> dict[str, float]:
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    eng.engine_cfg.scan_resistant_batch = scan_resistant
    l2 = CPUPrefixStore(l2_blocks, tenant_isolation=True) if l2_blocks > 0 else None
    eng.bm = BlockManager(l1_blocks, eng.engine_cfg.block_size, True, l2_store=l2, kv_cache=eng.kv_cache)
    eng.scheduler = Scheduler(eng.engine_cfg, eng.bm)
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    inter_ttfts, steady_ttfts, total_p, cached_p = [], [], 0, 0
    seen_tenants: set[str] = set()
    pinned_orgs = set(list(prefixes.keys())[:pin_top_k])

    for tid, tier, toks in events:
        sync()
        t0 = time.perf_counter()
        seq = eng.add_request(toks, sp, tenant_id=tid, tier=tier)
        while eng.scheduler.has_unfinished():
            eng.step()
        sync()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if tier == Tier.INTERACTIVE:
            inter_ttfts.append(dt_ms)
            total_p += len(toks)
            cached_p += seq.num_cached
            if tid in seen_tenants:
                steady_ttfts.append(dt_ms)
            else:
                seen_tenants.add(tid)
                if tid in pinned_orgs:
                    eng.bm.pin_prefix(prefixes[tid], tenant_id=tid, ttl_s=600.0)

    st = eng.bm.stats()
    return {
        "avg_ttft_ms": sum(inter_ttfts) / len(inter_ttfts),
        "steady_ttft_ms": sum(steady_ttfts) / max(len(steady_ttfts), 1),
        "l1_hit_pct": 100.0 * st["l1_hit_rate"],
        "eff_hit_pct": 100.0 * st["prefix_hit_rate"],
        "tokens_saved_pct": 100.0 * cached_p / max(total_p, 1),
        "l2_hits": st.get("l2_hits", 0),
        "l2_offloads": st.get("l2_offloads", 0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--preset", default="tiny", choices=["tiny", "v32_serving"])
    p.add_argument("--tenants", type=int, default=6)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--prefix-ratio", type=float, default=0.85)
    p.add_argument("--block-size", type=int, default=16)
    a = p.parse_args()

    cfg = ModelConfig.deepseek_v32_serving(num_layers=4) if a.preset == "v32_serving" else ModelConfig.tiny()
    dtype = "bfloat16" if (a.device == "cuda" and a.preset == "v32_serving") else ("float16" if a.device == "cuda" else "float32")
    req_blks = (a.prompt_len + a.block_size - 1) // a.block_size
    # L1 HBM holds only ~3 tenants out of 6 -> guarantees eviction pressure without L2!
    l1_blks = 3 * req_blks
    l2_blks = a.tenants * req_blks * 2

    ecfg = EngineConfig(block_size=a.block_size, num_blocks=l1_blks, max_batch_size=4, max_num_batched_tokens=max(4096, a.prompt_len * 2), use_cuda_graph=False, dtype=dtype)
    eng = NanoDSAEngine(cfg, ecfg, device=a.device, attn_mode=AttnMode.ABSORBED_SPLITK)
    eng.generate([[1, 2, 3, 4]], SamplingParams(max_tokens=1))

    prefixes, events = build_trace(a.tenants, a.rounds, a.prompt_len, a.prefix_ratio, cfg.vocab_size)
    r_plain = run_mode(eng, l1_blks, 0, False, 0, prefixes, events, a.device)
    r_slru = run_mode(eng, l1_blks, 0, True, 2, prefixes, events, a.device)
    r_hier = run_mode(eng, l1_blks, l2_blks, True, 2, prefixes, events, a.device)

    print(f"\n=== PR #3 Hierarchical Prefix Cache ({a.preset}, {a.device}, {a.tenants}T x {a.rounds}R, L={a.prompt_len}, L1={l1_blks} blks) ===")
    print("| Strategy | Effective Hit Rate (L1 / Total) | Prefill Saved | Steady TTFT (ms) | Speedup vs Plain |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for name, r in [
        ("1. Plain L1 LRU (Baseline)", r_plain),
        ("2. Scan-Resistant + TTL Pin (L1)", r_slru),
        ("3. L1 HBM + L2 Pinned CPU + SLRU + TTL", r_hier),
    ]:
        sp_x = r_plain["steady_ttft_ms"] / max(r["steady_ttft_ms"], 1e-6)
        print(f"| {name} | {r['l1_hit_pct']:.1f}% / **{r['eff_hit_pct']:.1f}%** | **{r['tokens_saved_pct']:.1f}%** | **{r['steady_ttft_ms']:.2f}** | **{sp_x:.2f}x** |")
    print(f"(L2 CPU DMA stats: offloads={r_hier['l2_offloads']}, l2_hits={r_hier['l2_hits']})")


if __name__ == "__main__":
    main()
