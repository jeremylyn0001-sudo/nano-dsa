"""PR #1 Benchmark: Multi-Tenant Prefix Cache (Claude Code / Codex style) & Tight-KV Admission.

Usage:
  python benchmarks/bench_prefix_multitenant.py --device cuda --preset v32 --num-layers 3 --prompt-len 4096 --prefix-ratio 0.85
"""

import argparse, time, torch
from nano_dsa import BlockManager, EngineConfig, ModelConfig, NanoDSAEngine, SamplingParams
from nano_dsa.model import AttnMode


def build_workload(tenants: int, turns: int, prompt_len: int, prefix_ratio: float, vocab: int, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    p_len = int(prompt_len * prefix_ratio)
    s_len = max(1, prompt_len - p_len)
    prefixes = {f"tenant_{t}": torch.randint(1, vocab, (p_len,), generator=g).tolist() for t in range(tenants)}
    return [
        (f"tenant_{t}", prefixes[f"tenant_{t}"] + torch.randint(1, vocab, (s_len,), generator=g).tolist())
        for _ in range(turns) for t in range(tenants)
    ]


def bench_admission(workload: list[tuple[str, list[int]]], bs: int, num_blocks: int) -> tuple[int, int]:
    bm_old, bm_new = BlockManager(num_blocks, bs), BlockManager(num_blocks, bs)
    adm_old = adm_new = 0
    for tid, toks in workload:
        if bm_old.can_allocate(len(toks)):
            bm_old.allocate_seq(toks, tid)
            adm_old += 1
        if bm_new.can_allocate(toks, tid):
            bm_new.allocate_seq(toks, tid)
            adm_new += 1
    return adm_old, adm_new


def bench_ttft(cfg: ModelConfig, workload: list[tuple[str, list[int]]], bs: int, num_blocks: int, dev: str, dtype: str):
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    ecfg = EngineConfig(block_size=bs, num_blocks=num_blocks, max_batch_size=8, max_num_batched_tokens=max(4096, len(workload[0][1]) * 2), use_cuda_graph=False, dtype=dtype)
    eng = NanoDSAEngine(cfg, ecfg, device=dev, attn_mode=AttnMode.ABSORBED_SPLITK)
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    eng.generate([workload[0][1][: min(32, len(workload[0][1]))]], sp, tenant_ids=["_w"])

    cold = []
    for i, (_, toks) in enumerate(workload):
        sync(); t0 = time.perf_counter()
        eng.generate([toks], sp, tenant_ids=[f"_c{i}"])
        sync(); cold.append((time.perf_counter() - t0) * 1000.0)

    eng.bm = eng.scheduler.bm = BlockManager(num_blocks, bs, tenant_isolation=True)
    warm, saved, total = [], 0, 0
    for tid, toks in workload:
        total += len(toks)
        sync(); t0 = time.perf_counter()
        seq = eng.add_request(toks, sp, tenant_id=tid)
        while eng.scheduler.has_unfinished():
            eng.step()
        sync(); warm.append((time.perf_counter() - t0) * 1000.0)
        saved += seq.num_cached

    n_t = len({t for t, _ in workload})
    c_all, w_all = sum(cold) / len(cold), sum(warm) / len(warm)
    c_st, w_st = sum(cold[n_t:]) / max(len(cold) - n_t, 1), sum(warm[n_t:]) / max(len(warm) - n_t, 1)
    return c_all, w_all, c_st, w_st, 100.0 * saved / max(total, 1), 100.0 * eng.bm.prefix_hit_rate, eng.bm.evictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--preset", default="tiny", choices=["tiny", "v32"])
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--tenants", type=int, default=4)
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--prefix-ratio", type=float, default=0.85)
    p.add_argument("--block-size", type=int, default=16)
    a = p.parse_args()

    cfg = ModelConfig.deepseek_v32(a.num_layers) if a.preset == "v32" else ModelConfig.tiny()
    dtype = "bfloat16" if (a.device == "cuda" and a.preset == "v32") else ("float16" if a.device == "cuda" else "float32")
    wl = build_workload(a.tenants, a.turns, a.prompt_len, a.prefix_ratio, cfg.vocab_size)
    req_blks = (a.prompt_len + a.block_size - 1) // a.block_size
    suf_blks = (max(1, a.prompt_len - int(a.prompt_len * a.prefix_ratio)) + a.block_size - 1) // a.block_size
    # Size tight KV pool to hold 1 cold turn + (turns-1) shared-prefix suffixes per tenant
    tight_blks = a.tenants * (req_blks + suf_blks * max(a.turns - 1, 1))
    adm_old, adm_new = bench_admission(wl, a.block_size, tight_blks)
    c_all, w_all, c_st, w_st, saved_pct, hit_pct, evict = bench_ttft(cfg, wl, a.block_size, a.tenants * req_blks * 2 + 16, a.device, dtype)

    print(f"\n=== PR #1 Multi-Tenant Prefix Cache ({a.preset}, {a.device}, {a.tenants}Tx{a.turns}turns, L={a.prompt_len}, prefix={int(a.prefix_ratio*100)}%) ===")
    print("| Metric | Cold / Legacy | Tenant O(1) LRU | Gain |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Concurrent Admission (KV={tight_blks} blks) | {adm_old}/{len(wl)} | {adm_new}/{len(wl)} | **{adm_new/max(adm_old,1):.2f}x** |")
    print(f"| Avg TTFT all turns (ms) | {c_all:.2f} | {w_all:.2f} | **{c_all/max(w_all,1e-6):.2f}x** |")
    print(f"| Steady-State Multi-Turn TTFT (ms) | {c_st:.2f} | {w_st:.2f} | **{c_st/max(w_st,1e-6):.2f}x** |")
    print(f"| Prefill Saved / Prefix Hit Rate | 0.0% / 0.0% | {saved_pct:.1f}% / {hit_pct:.1f}% | evictions={evict} |")


if __name__ == "__main__":
    main()
