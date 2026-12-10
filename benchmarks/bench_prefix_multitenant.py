"""PR #1 Benchmark: Multi-Tenant Agentic Prefix Cache (Claude Code / Codex style) & Tight-KV Admission.

Simulates N concurrent tenants where each tenant runs multiple coding-agent turns sharing a large
tenant-private system + repository context prefix, comparing:
  1. Cold Baseline (no prefix cache)
  2. Tenant-Isolated O(1) LRU Prefix Cache + Prefix-Aware Admission

Usage:
  CPU smoke test:
    python benchmarks/bench_prefix_multitenant.py --device cpu --preset tiny
  GPU real-benefit run (1x RTX 4090 / A10 / L40 / A100):
    python benchmarks/bench_prefix_multitenant.py --device cuda --preset v32 --num-layers 3 --prompt-len 2048
"""

import argparse
import time
import torch

from nano_dsa import BlockManager, EngineConfig, ModelConfig, NanoDSAEngine, SamplingParams
from nano_dsa.model import AttnMode


def build_workload(
    num_tenants: int,
    turns_per_tenant: int,
    prompt_len: int,
    prefix_ratio: float,
    vocab_size: int,
    seed: int = 42,
) -> list[tuple[str, list[int]]]:
    """Generate interleaved multi-tenant multi-turn prompts (simulating Claude Code / Codex sessions)."""
    g = torch.Generator().manual_seed(seed)
    prefix_len = int(prompt_len * prefix_ratio)
    suffix_len = max(1, prompt_len - prefix_len)

    tenant_prefixes = {
        f"tenant_{t}": torch.randint(1, vocab_size, (prefix_len,), generator=g).tolist()
        for t in range(num_tenants)
    }
    workload: list[tuple[str, list[int]]] = []
    # Interleave turns across tenants (realistic concurrent MaaS arrival pattern)
    for turn in range(turns_per_tenant):
        for t in range(num_tenants):
            tid = f"tenant_{t}"
            suffix = torch.randint(1, vocab_size, (suffix_len,), generator=g).tolist()
            workload.append((tid, tenant_prefixes[tid] + suffix))
    return workload


def bench_tight_pool_admission(
    workload: list[tuple[str, list[int]]], block_size: int, num_blocks: int
) -> dict[str, float]:
    """Measure concurrent admission gain of Prefix-Aware can_allocate vs legacy length-only check."""
    bm_legacy = BlockManager(num_blocks=num_blocks, block_size=block_size, tenant_isolation=True)
    bm_aware = BlockManager(num_blocks=num_blocks, block_size=block_size, tenant_isolation=True)

    admitted_legacy = admitted_aware = 0
    active_legacy: list[tuple[list[int], str]] = []
    active_aware: list[tuple[list[int], str]] = []

    for tid, toks in workload:
        if bm_legacy.can_allocate(len(toks)):
            bt, _ = bm_legacy.allocate_seq(toks, tid)
            active_legacy.append((bt, tid))
            admitted_legacy += 1
        if bm_aware.can_allocate(toks, tid):
            bt, _ = bm_aware.allocate_seq(toks, tid)
            active_aware.append((bt, tid))
            admitted_aware += 1

    for bt, tid in active_legacy:
        bm_legacy.free_seq(bt, tid)
    for bt, tid in active_aware:
        bm_aware.free_seq(bt, tid)

    return {
        "total_reqs": len(workload),
        "legacy_admitted": admitted_legacy,
        "aware_admitted": admitted_aware,
        "admission_gain_x": admitted_aware / max(admitted_legacy, 1),
        "aware_prefix_hit_rate": bm_aware.prefix_hit_rate,
    }


def bench_ttft_end_to_end(
    cfg: ModelConfig,
    workload: list[tuple[str, list[int]]],
    block_size: int,
    num_blocks: int,
    device: str,
    dtype: str,
) -> dict[str, float]:
    """Measure cold vs tenant-isolated prefix-cached TTFT across interleaved multi-tenant turns."""
    def _sync():
        if device == "cuda":
            torch.cuda.synchronize()

    ecfg = EngineConfig(
        block_size=block_size,
        num_blocks=num_blocks,
        max_batch_size=8,
        max_num_batched_tokens=max(4096, len(workload[0][1]) * 2),
        use_cuda_graph=False,
        dtype=dtype,
        tenant_isolation=True,
    )
    engine = NanoDSAEngine(cfg, ecfg, device=device, attn_mode=AttnMode.ABSORBED_SPLITK)
    sampling = SamplingParams(max_tokens=1, temperature=0.0)

    # Warmup
    engine.generate([workload[0][1][: min(32, len(workload[0][1]))]], sampling, tenant_ids=["_warmup"])

    # 1. Cold baseline: unique tenant_id per request prevents any prefix reuse
    cold_ttfts = []
    for idx, (_, toks) in enumerate(workload):
        _sync()
        t0 = time.perf_counter()
        engine.generate([toks], sampling, tenant_ids=[f"_cold_{idx}"])
        _sync()
        cold_ttfts.append((time.perf_counter() - t0) * 1000.0)

    # Reset block manager cleanly for warm multi-tenant run
    engine.bm = BlockManager(num_blocks=num_blocks, block_size=block_size, tenant_isolation=True)
    engine.scheduler.bm = engine.bm

    # 2. Tenant-isolated O(1) LRU Prefix Cache run
    warm_ttfts = []
    total_prompt_tokens = 0
    total_cached_tokens = 0
    for tid, toks in workload:
        total_prompt_tokens += len(toks)
        _sync()
        t0 = time.perf_counter()
        seq = engine.add_request(toks, sampling, tenant_id=tid)
        while engine.scheduler.has_unfinished():
            engine.step()
        _sync()
        warm_ttfts.append((time.perf_counter() - t0) * 1000.0)
        total_cached_tokens += seq.num_cached

    cold_avg = sum(cold_ttfts) / len(cold_ttfts)
    warm_avg = sum(warm_ttfts) / len(warm_ttfts)
    # Skip first turn per tenant to report steady-state multi-turn TTFT
    n_tenants = len({tid for tid, _ in workload})
    steady_cold = sum(cold_ttfts[n_tenants:]) / max(len(cold_ttfts) - n_tenants, 1)
    steady_warm = sum(warm_ttfts[n_tenants:]) / max(len(warm_ttfts) - n_tenants, 1)

    return {
        "cold_avg_ttft_ms": cold_avg,
        "warm_avg_ttft_ms": warm_avg,
        "overall_ttft_speedup": cold_avg / max(warm_avg, 1e-6),
        "steady_cold_ttft_ms": steady_cold,
        "steady_warm_ttft_ms": steady_warm,
        "steady_ttft_speedup": steady_cold / max(steady_warm, 1e-6),
        "prefill_tokens_saved_pct": 100.0 * total_cached_tokens / max(total_prompt_tokens, 1),
        "prefix_hit_rate_pct": 100.0 * engine.bm.prefix_hit_rate,
        "evictions": engine.bm.evictions,
    }


def main():
    p = argparse.ArgumentParser(description="PR #1 Multi-Tenant Prefix Cache & Tight-KV Admission Benchmark")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--preset", default="tiny", choices=["tiny", "v32"])
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--tenants", type=int, default=4)
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--prefix-ratio", type=float, default=0.80)
    p.add_argument("--block-size", type=int, default=16)
    args = p.parse_args()

    cfg = ModelConfig.deepseek_v32(num_layers=args.num_layers) if args.preset == "v32" else ModelConfig.tiny()
    dtype = "bfloat16" if (args.device == "cuda" and args.preset == "v32") else ("float16" if args.device == "cuda" else "float32")

    workload = build_workload(args.tenants, args.turns, args.prompt_len, args.prefix_ratio, cfg.vocab_size)
    blocks_per_req = (args.prompt_len + args.block_size - 1) // args.block_size
    # Tight pool sized to hold ~1.8x single-turn blocks per tenant -> forces prefix reuse to admit concurrent turns
    tight_blocks = max(args.tenants * blocks_per_req + args.tenants * 2, blocks_per_req * 2)
    adm = bench_tight_pool_admission(workload, args.block_size, tight_blocks)

    # Full pool for TTFT ablation
    ttft_blocks = args.tenants * blocks_per_req * 2 + 16
    ttft = bench_ttft_end_to_end(cfg, workload, args.block_size, ttft_blocks, args.device, dtype)

    print(f"\n=== PR #1 Multi-Tenant Prefix Cache Benchmark ({args.preset}, {args.device}, {args.tenants} tenants x {args.turns} turns, L={args.prompt_len}, prefix={int(args.prefix_ratio*100)}%) ===")
    print("| Metric | Cold / Legacy | Tenant-Isolated O(1) LRU | Gain |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Concurrent Requests Admitted (Tight KV={tight_blocks} blks) | {adm['legacy_admitted']}/{adm['total_reqs']} | {adm['aware_admitted']}/{adm['total_reqs']} | **{adm['admission_gain_x']:.2f}x** |")
    print(f"| Avg TTFT (all turns, ms) | {ttft['cold_avg_ttft_ms']:.2f} | {ttft['warm_avg_ttft_ms']:.2f} | **{ttft['overall_ttft_speedup']:.2f}x** |")
    print(f"| Steady-State Multi-Turn TTFT (ms) | {ttft['steady_cold_ttft_ms']:.2f} | {ttft['steady_warm_ttft_ms']:.2f} | **{ttft['steady_ttft_speedup']:.2f}x** |")
    print(f"| Prefill Tokens Saved / Prefix Hit Rate | 0.0% / 0.0% | {ttft['prefill_tokens_saved_pct']:.1f}% / {ttft['prefix_hit_rate_pct']:.1f}% | evictions={ttft['evictions']} |")


if __name__ == "__main__":
    main()
