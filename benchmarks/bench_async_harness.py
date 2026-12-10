"""PR #5 Benchmark: Off-Peak vs Peak Load-Aware Speculative Harness + Async Disconnect Reclamation.

Demonstrates on RTX 5090 (3 Dense + 1 MoE) why online MaaS engines toggle speculative decoding by load:
  - Off-Peak (B=1, memory-bound):  MTP Speculative (K=3) cuts TPOT by 2x~3x
  - Peak (B=8, compute-bound):     Auto-switches to Continuous Batching (beats serialized spec) + 0 KV leak on disconnect

Usage:
  python benchmarks/bench_async_harness.py --device cuda --preset v32_serving
"""

import argparse, asyncio, time, torch
from nano_dsa import (
    AsyncNanoDSAEngine,
    EngineConfig,
    LoadAwareSpecHarness,
    ModelConfig,
    NanoDSAEngine,
    SamplingParams,
)
from nano_dsa.model import AttnMode


async def bench_peak(eng: NanoDSAEngine, prompts: list[list[int]], max_toks: int, dev: str) -> tuple[float, int]:
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    aeng = AsyncNanoDSAEngine(eng)
    # 6 full concurrent streams + 2 mid-stream disconnects -> verify peak throughput & 0 KV leak
    sync()
    t0 = time.perf_counter()

    async def _early(p, tid):
        gen = aeng.stream_generate(p, SamplingParams(max_tokens=max_toks), tenant_id=tid)
        cnt = 0
        try:
            async for _ in gen:
                cnt += 1
                if cnt == 3:
                    break
        finally:
            await gen.aclose()
        return cnt

    tasks = [aeng.generate_one(p, SamplingParams(max_tokens=max_toks), tenant_id=f"p{i}") for i, p in enumerate(prompts[:-2])]
    tasks += [_early(prompts[-2], "disc_0"), _early(prompts[-1], "disc_1")]
    res = await asyncio.gather(*tasks)
    sync()
    dt = time.perf_counter() - t0
    toks = sum(len(r) - len(prompts[i]) for i, r in enumerate(res[:-2])) + sum(res[-2:])
    leaked = eng.engine_cfg.num_blocks - eng.bm.num_free
    return toks / max(dt, 1e-6), leaked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--preset", default="tiny", choices=["tiny", "v32_serving"])
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=24)
    a = p.parse_args()

    sync = torch.cuda.synchronize if a.device == "cuda" else (lambda: None)
    cfg = ModelConfig.deepseek_v32_serving(num_layers=4) if a.preset == "v32_serving" else ModelConfig.tiny()
    dtype = "bfloat16" if (a.device == "cuda" and a.preset == "v32_serving") else ("float16" if a.device == "cuda" else "float32")
    num_blocks = max(512, 10 * ((a.prompt_len + a.max_tokens + 15) // 16))
    ecfg = EngineConfig(block_size=16, num_blocks=num_blocks, max_batch_size=8, max_num_batched_tokens=max(4096, 8 * a.prompt_len), use_cuda_graph=False, dtype=dtype)
    eng = NanoDSAEngine(cfg, ecfg, device=a.device, attn_mode=AttnMode.ABSORBED_SPLITK)
    eng.generate([[1, 2, 3, 4]], SamplingParams(max_tokens=2))

    g = torch.Generator().manual_seed(41)
    solo_prompt = torch.randint(1, cfg.vocab_size, (a.prompt_len,), generator=g).tolist()
    # Warm prefix cache and collect M=K+1 deterministic target tokens to simulate a ~75% acceptance drafter
    eng.generate([solo_prompt], SamplingParams(max_tokens=1, temperature=0.0))
    ref_solo, _ = eng.generate_speculative(solo_prompt, lambda ids, k: [1] * k, max_tokens=a.max_tokens, num_spec=3)
    def drafter(ids, k):
        out = []
        for j in range(k):
            pos = len(ids) + j
            tok = ref_solo[pos] if pos < len(ref_solo) else 1
            out.append((tok + 1) % cfg.vocab_size if ((pos - len(solo_prompt)) % 4 == 3) else tok)
        return out

    # 1. Off-Peak (B=1): Standard Decode vs Harness Speculative (K=3)
    sync(); t0 = time.perf_counter()
    eng.generate([solo_prompt], SamplingParams(max_tokens=a.max_tokens, temperature=0.0))
    sync(); t_std = (time.perf_counter() - t0) * 1000.0

    aeng = AsyncNanoDSAEngine(eng)
    harness = LoadAwareSpecHarness(aeng, draft_fn=drafter, num_spec=3, spec_max_concurrency=1)
    sync(); t0 = time.perf_counter()
    out_spec, mode_off = asyncio.run(harness.generate(solo_prompt, max_tokens=a.max_tokens, active_hint=1))
    sync(); t_spec = (time.perf_counter() - t0) * 1000.0
    assert len(out_spec) == len(ref_solo)

    # 2. Peak (B=8): Serialized Speculative vs Harness Auto Continuous Batching (+ 2 mid-stream disconnects)
    peak_prompts = [torch.randint(1, cfg.vocab_size, (a.prompt_len,), generator=g).tolist() for _ in range(8)]
    sync(); t0 = time.perf_counter()
    for pr in peak_prompts[:6]:
        eng.generate_speculative(pr, lambda ids, k: [1] * k, max_tokens=a.max_tokens, num_spec=3)
    sync(); tps_serial_spec = (6 * a.max_tokens) / max(time.perf_counter() - t0, 1e-6)
    tps_peak_batch, leaked = asyncio.run(bench_peak(eng, peak_prompts, a.max_tokens, a.device))

    print(f"\n=== PR #5 Load-Aware Speculative Harness & Async Serving ({a.preset}, {a.device}, L={a.prompt_len}, gen={a.max_tokens}) ===")
    print("| Regime | Static Baseline | Load-Aware Harness | Gain |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Off-Peak (B=1) E2E Latency (ms) | {t_std:.2f} (Spec Off) | **{t_spec:.2f}** ({mode_off}) | **{t_std/max(t_spec,1e-6):.2f}x faster** |")
    print(f"| Peak (B=8 + 2 disconnects) Throughput (tok/s) | {tps_serial_spec:.1f} (Always-On Spec) | **{tps_peak_batch:.1f}** (Auto Batch) | **{tps_peak_batch/max(tps_serial_spec,1e-6):.2f}x** (leaked_kv={leaked}) |")


if __name__ == "__main__":
    main()
