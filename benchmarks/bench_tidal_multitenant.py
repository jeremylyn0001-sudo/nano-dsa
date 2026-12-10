"""PR #2 Benchmark: Multi-Tenant Peak/Off-Peak Tidal Scheduling (VTC + Sarathi + DeepSeek Tide).

Simulates a 3-phase MaaS workload on 3 Dense + 1 MoE DeepSeek-V3.2-width model:
  Phase 1 (Off-Peak): BATCH background jobs backfill idle GPU
  Phase 2 (Peak):     Heavy interactive tenant floods + Light interactive tenant (Claude Code/Codex) + trickling BATCH
  Phase 3 (Recovery): Returns to OFF_PEAK and drains remaining BATCH work-conservingly

Usage:
  python benchmarks/bench_tidal_multitenant.py --device cuda --preset v32_serving
"""

import argparse, time, torch
from nano_dsa import BlockManager, EngineConfig, ModelConfig, NanoDSAEngine, SamplingParams, Scheduler, Tier
from nano_dsa.model import AttnMode


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))]


def build_trace(vocab: int, prompt_len: int, seed: int = 7) -> list[tuple[int, str, Tier, list[int], int]]:
    """Return list of (arrive_step, tenant_id, tier, prompt_ids, max_tokens)."""
    g = torch.Generator().manual_seed(seed)
    mk = lambda n: torch.randint(1, vocab, (n,), generator=g).tolist()
    light_sys = mk(int(prompt_len * 0.75))
    trace = []
    # Phase 1 (Off-Peak, step 0): 6 background BATCH jobs
    for _ in range(6):
        trace.append((0, "batch_night", Tier.BATCH, mk(prompt_len), 16))
    # Phase 2 (Peak burst, steps 2..9): heavy tenant floods 6 interactive; light tenant arrives intermittently + 4 batch
    for k in range(6):
        trace.append((2 + (k // 3), "heavy_org", Tier.INTERACTIVE, mk(prompt_len), 14))
    for step in (3, 4, 6, 8):
        trace.append((step, "light_dev", Tier.INTERACTIVE, light_sys + mk(max(16, prompt_len - len(light_sys))), 12))
    for step in (4, 5, 7, 9):
        trace.append((step, "batch_night", Tier.BATCH, mk(prompt_len), 14))
    return sorted(trace, key=lambda x: x[0])


def run_policy(eng: NanoDSAEngine, policy: str, num_blocks: int, trace: list, dev: str) -> dict[str, float]:
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    eng.engine_cfg.scheduling_policy = policy
    eng.engine_cfg.kv_low_watermark = 0.65
    eng.engine_cfg.kv_high_watermark = 0.80
    eng.engine_cfg.kv_overload_watermark = 0.95
    eng.engine_cfg.max_consecutive_prefills = 1
    eng.bm = BlockManager(num_blocks, eng.engine_cfg.block_size, tenant_isolation=True)
    eng.scheduler = Scheduler(eng.engine_cfg, eng.bm)

    idx, step_i, seqs = 0, 0, []
    sync()
    t0 = time.perf_counter()
    while idx < len(trace) or eng.scheduler.has_unfinished():
        while idx < len(trace) and trace[idx][0] <= step_i:
            _, tid, tier, toks, mtok = trace[idx]
            s = eng.add_request(toks, SamplingParams(max_tokens=mtok, temperature=0.0), tenant_id=tid, tier=tier)
            if s is not None:
                seqs.append(s)
            idx += 1
        if eng.scheduler.has_unfinished():
            eng.step()
            sync()
        step_i += 1
    elapsed = time.perf_counter() - t0

    inter = [s for s in seqs if s.tier == Tier.INTERACTIVE]
    light = [s for s in inter if s.tenant_id == "light_dev"]
    heavy = [s for s in inter if s.tenant_id == "heavy_org"]
    gen_toks = sum(len(s.token_ids) - s.num_prompt for s in seqs)
    return {
        "light_ttft_p50": pct([s.ttft_ms for s in light], 50),
        "light_ttft_p99": pct([s.ttft_ms for s in light], 99),
        "inter_ttft_p99": pct([s.ttft_ms for s in inter], 99),
        "inter_tpot_p99": pct([s.tpot_ms for s in inter], 99),
        "heavy_ttft_p50": pct([s.ttft_ms for s in heavy], 50),
        "inter_preempts": sum(s.preemptions for s in inter),
        "total_preempts": eng.scheduler.preemptions,
        "recomputed_toks": eng.scheduler.recomputed_tokens,
        "rejected": eng.scheduler.rejected,
        "throughput_tps": gen_toks / max(elapsed, 1e-6),
        "done_reqs": len(seqs),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--preset", default="tiny", choices=["tiny", "v32_serving"])
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--block-size", type=int, default=16)
    a = p.parse_args()

    cfg = ModelConfig.deepseek_v32_serving(num_layers=4) if a.preset == "v32_serving" else ModelConfig.tiny()
    dtype = "bfloat16" if (a.device == "cuda" and a.preset == "v32_serving") else ("float16" if a.device == "cuda" else "float32")
    # Tight KV pool (~6 concurrent prompts) to trigger realistic Peak/Off-Peak contention & preemption
    num_blocks = max(32, 6 * ((a.prompt_len + 16 + a.block_size - 1) // a.block_size))
    ecfg = EngineConfig(block_size=a.block_size, num_blocks=num_blocks, max_batch_size=4, max_num_batched_tokens=max(2048, a.prompt_len * 2), use_cuda_graph=False, dtype=dtype)
    eng = NanoDSAEngine(cfg, ecfg, device=a.device, attn_mode=AttnMode.ABSORBED_SPLITK)
    eng.generate([[1, 2, 3, 4]], SamplingParams(max_tokens=2))  # warmup

    trace = build_trace(cfg.vocab_size, a.prompt_len)
    r_fcfs = run_policy(eng, "fcfs", num_blocks, trace, a.device)
    r_tidal = run_policy(eng, "tidal_vtc", num_blocks, trace, a.device)

    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if a.device == "cuda" else 0.0
    print(f"\n=== PR #2 Multi-Tenant Tidal-VTC ({a.preset}, {a.device}, KV={num_blocks} blks, L={a.prompt_len}, peak_vram={vram_gb:.1f}GB) ===")
    print("| Metric | FCFS Baseline | Tidal-VTC + Sarathi | Improvement |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Light-Tenant TTFT P50 / P99 (ms) | {r_fcfs['light_ttft_p50']:.1f} / {r_fcfs['light_ttft_p99']:.1f} | {r_tidal['light_ttft_p50']:.1f} / {r_tidal['light_ttft_p99']:.1f} | **{r_fcfs['light_ttft_p99']/max(r_tidal['light_ttft_p99'],1e-3):.2f}x faster P99** |")
    print(f"| All-Interactive TTFT P99 (ms) | {r_fcfs['inter_ttft_p99']:.1f} | {r_tidal['inter_ttft_p99']:.1f} | **{r_fcfs['inter_ttft_p99']/max(r_tidal['inter_ttft_p99'],1e-3):.2f}x** |")
    print(f"| Interactive TPOT P99 (ms) | {r_fcfs['inter_tpot_p99']:.2f} | {r_tidal['inter_tpot_p99']:.2f} | **{r_fcfs['inter_tpot_p99']/max(r_tidal['inter_tpot_p99'],1e-3):.2f}x** |")
    print(f"| Interactive Preemptions | {r_fcfs['inter_preempts']} | {r_tidal['inter_preempts']} | **batch-first protected** |")
    print(f"| Total Preemptions / Recomputed Toks | {r_fcfs['total_preempts']} / {r_fcfs['recomputed_toks']} | {r_tidal['total_preempts']} / {r_tidal['recomputed_toks']} | rejected={r_tidal['rejected']} |")
    print(f"| Decode Throughput (tok/s) | {r_fcfs['throughput_tps']:.1f} | {r_tidal['throughput_tps']:.1f} | done={r_tidal['done_reqs']}/{len(trace)} |")


if __name__ == "__main__":
    main()
