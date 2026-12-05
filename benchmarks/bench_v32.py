"""Unified single-GPU benchmark suite for nano-dsa (RTX 4090 / 4090 D).

Suites (--suite):
  ablation  : Real DeepSeek-V3.2 3L DSA incremental ablation (S1..S7) + |dLogLoss| & KL < 1e-2 check
  fp8       : Native block-wise FP8 (W8A16, S8) vs cuBLAS BF16 (S7) on real V3.2 weights
  pytorch   : Standalone kernel & real V3.2 3L DSA vs PyTorch 2.8 SDPA & torch.compile(reduce-overhead)
  bandwidth : Cold-L2 (160MB flush) true HBM memory bandwidth saturation curve (GB/s & % peak)
  e2e       : 12-layer NanoDSAEngine Continuous Batching (TTFT/TPOT/tok/s) + 16K single-step Decode
  all       : Run every suite sequentially
"""

import argparse
import time
import torch
import torch.nn.functional as F

from nano_dsa import EngineConfig, ModelConfig, NanoDSAEngine, SamplingParams
from nano_dsa.engine import BucketedCUDAGraphRunner
from nano_dsa.kernels import (
    compute_num_kv_splits,
    dsa_sparse_decode,
    fast_topk,
    fp8_absorb_o,
    fp8_absorb_q,
    fp8_block_linear,
    fused_add_rmsnorm,
    fused_rmsnorm,
    fused_rope,
    fused_swiglu,
    has_cuda_ops,
)
from nano_dsa.model import AttnMode, ForwardContext
from nano_dsa.weights import dequant_fp8_block, load_deepseek_v32_layers, quantize_lm_head_fp8

PEAK_BW = 1008.0


def time_ms(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def time_graph_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(3):
        out = fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return time_ms(g.replay, warmup=warmup, iters=iters)


def accuracy_check(logits_ref: torch.Tensor, logits_opt: torch.Tensor) -> tuple[float, float, str]:
    lr, lo = F.log_softmax(logits_ref.float(), -1), F.log_softmax(logits_opt.float(), -1)
    kl = (lr.exp() * (lr - lo)).sum(-1).mean().item()
    tgt = logits_ref.argmax(-1)
    dl = abs(F.nll_loss(lo, tgt).item() - F.nll_loss(lr, tgt).item())
    return dl, kl, "PASS" if (dl < 1e-2 and kl < 1e-2) else "FAIL"


def _load_v32(ckpt_dir: str, num_blocks: int, keep_fp8: bool = False, kv_dtype: str = "auto", fp8_lm_head: bool = False) -> NanoDSAEngine:
    mcfg = ModelConfig.deepseek_v32(num_layers=3)
    ecfg = EngineConfig(block_size=16, num_blocks=num_blocks, max_batch_size=16, use_cuda_graph=False, dtype="bfloat16", kv_dtype=kv_dtype, allocate_all_index_k=True)
    eng = NanoDSAEngine(mcfg, ecfg, device="cuda", attn_mode=AttnMode.ABSORBED_SPLITK)
    load_deepseek_v32_layers(eng.model, ckpt_dir, dtype=torch.bfloat16, device="cuda", keep_fp8=keep_fp8, fp8_lm_head=fp8_lm_head)
    return eng


def _make_decode_inputs(eng: NanoDSAEngine, bsz: int, L: int):
    dev = eng.device
    nb = L // 16 + 1
    tok = torch.randint(100, 50000, (bsz,), device=dev)
    x = eng.model.embed(tok)
    bt = torch.arange(bsz * nb, dtype=torch.int32, device=dev).view(bsz, nb)
    pos = torch.full((bsz,), L - 1, dtype=torch.long, device=dev)
    slot = torch.arange(bsz, dtype=torch.int32, device=dev) * (nb * 16) + (L - 1)
    slen = torch.full((bsz,), L, dtype=torch.int32, device=dev)
    return tok, x, bt, pos, slot, slen


@torch.inference_mode()
def suite_ablation(ckpt_dir: str, L: int = 16384):
    eng = _load_v32(ckpt_dir, num_blocks=(L // 16 + 2) * 8 + 16, keep_fp8=False)
    dev = eng.device
    # Prefill L=512 to evaluate exact accuracy on real activations
    L_acc = 512
    prompt = torch.randint(100, 50000, (L_acc,), device=dev)
    bt_a = torch.arange(L_acc // 16 + 2, dtype=torch.int32, device=dev).unsqueeze(0)
    eng.model(prompt, ForwardContext(True, torch.arange(L_acc, device=dev), torch.arange(L_acc, dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc], dtype=torch.int32, device=dev), L_acc, eng.kv_cache, [0, L_acc], AttnMode.ABSORBED_NO_SHARE))
    x_a = eng.model.embed(torch.randint(100, 50000, (1,), device=dev))

    def eval_logits(kw: dict) -> torch.Tensor:
        ctx = ForwardContext(False, torch.tensor([L_acc], device=dev), torch.tensor([L_acc], dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc + 1], dtype=torch.int32, device=dev), L_acc + 1, eng.kv_cache, **kw)
        h = x_a
        for lyr in eng.model.layers:
            h = h + lyr.attn(lyr.attn_norm(h), ctx, eng.model.rope_mla, eng.model.rope_idx)
        return eng.model.lm_head(eng.model.norm(h))

    steps = [
        ("S1: Expanded + Masked (base)", dict(attn_mode=AttnMode.EXPANDED_MASKED, use_packed_bmm=False, block_h=16, reuse_workspace=False), False),
        ("S2: +Absorbed (einsum,noShare)", dict(attn_mode=AttnMode.ABSORBED_NO_SHARE, use_packed_bmm=False, block_h=16, reuse_workspace=False), False),
        ("S3: +IndexShare (NoSplit S=1)", dict(attn_mode=AttnMode.ABSORBED_NOSPLIT, use_packed_bmm=False, block_h=16, reuse_workspace=False), False),
        ("S4: +Dynamic Split-K (BH=16)", dict(attn_mode=AttnMode.ABSORBED_SPLITK, use_packed_bmm=False, block_h=16, reuse_workspace=False), False),
        ("S5: +Packed bmm + Fused qkv_a", dict(attn_mode=AttnMode.ABSORBED_SPLITK, use_packed_bmm=True, block_h=16, reuse_workspace=True), False),
        ("S7: +Bucketed CUDA Graph", dict(attn_mode=AttnMode.ABSORBED_SPLITK, use_packed_bmm=True, block_h=16, reuse_workspace=True), True),
    ]
    ref_logits = eval_logits(steps[0][1])
    acc = {name: accuracy_check(ref_logits, eval_logits(kw)) for name, kw, _ in steps}

    eng.kv_cache.kv_latent.normal_(std=0.02); eng.kv_cache.k_rope.normal_(std=0.02); eng.kv_cache.index_k.normal_(std=0.02)
    for bsz in (1, 8):
        _, x_b, bt_b, pos_b, slot_b, slen_b = _make_decode_inputs(eng, bsz, L)
        print(f"\n=== [Ablation] REAL DeepSeek-V3.2 3L DSA (B={bsz}, L={L}, H=128, BF16) ===")
        print(f"{'Step':32s} | {'ms/L':>7s} | {'tok/s/L':>9s} | {'vs S1':>7s} | {'|dLogL|':>8s} | {'KL':>8s} | {'<1e-2':>5s}")
        base = None
        for name, kw, graph in steps:
            def run(kw=kw):
                ctx = ForwardContext(False, pos_b, slot_b, bt_b, slen_b, L, eng.kv_cache, **kw)
                h = x_b
                for lyr in eng.model.layers:
                    h = lyr.attn(lyr.attn_norm(h), ctx, eng.model.rope_mla, eng.model.rope_idx)
                return h

            ms = (time_graph_ms(run) if graph else time_ms(run, warmup=5, iters=25)) / 3.0
            base = base or ms
            dl, kl, ok = acc[name]
            print(f"{name:32s} | {ms:7.3f} | {bsz/(ms*1e-3):9.1f} | {base/ms:6.2f}x | {dl:8.5f} | {kl:8.5f} | {ok:>5s}")


@torch.inference_mode()
def suite_fp8(ckpt_dir: str, L: int = 16384):
    dev = torch.device("cuda")
    print("\n=== [FP8-1] W8A16 Block-FP8 Linear vs cuBLAS BF16 (B=1, RTX 4090 D) ===")
    print(f"{'Layer':12s} | {'Shape':>13s} | {'BF16(ms)':>9s} | {'FP8(ms)':>9s} | {'Speedup':>7s} | {'FP8 EffBW':>10s}")
    for name, n, k in [("q_b_proj", 24576, 1536), ("o_proj", 7168, 16384), ("ffn_gate", 18432, 7168), ("ffn_down", 7168, 18432)]:
        x = torch.randn(1, k, device=dev, dtype=torch.bfloat16) * 0.1
        wf = (torch.randn(n, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
        ws = torch.rand((n + 127) // 128, (k + 127) // 128, device=dev, dtype=torch.float32) * 0.05 + 0.01
        wb = dequant_fp8_block(wf, ws, dtype=torch.bfloat16)
        tb, tf = time_ms(lambda: F.linear(x, wb)), time_ms(lambda: fp8_block_linear(x, wf, ws))
        print(f"{name:12s} | {f'({n},{k})':>13s} | {tb:9.4f} | {tf:9.4f} | {tb/tf:6.2f}x | {(n*k/1e9)/(tf*1e-3):7.1f}GB/s")

    # Compare S7 (BF16) vs S8 (FP8) on real V3.2 3L
    results, logits_map = {}, {}
    torch.manual_seed(42)
    L_acc = 512
    prompt = torch.randint(100, 50000, (L_acc,), device=dev)
    tok_a = torch.randint(100, 50000, (1,), device=dev)
    bt_a = torch.arange(L_acc // 16 + 2, dtype=torch.int32, device=dev).unsqueeze(0)
    lm_w = norm_w = None

    for tag, keep_fp8 in [("BF16 (S7)", False), ("FP8 (S8)", True)]:
        torch.manual_seed(42)
        eng = _load_v32(ckpt_dir, num_blocks=1100, keep_fp8=keep_fp8)
        if lm_w is None:
            lm_w, norm_w = eng.model.lm_head.weight.detach().cpu().clone(), eng.model.norm.weight.detach().cpu().clone()
        else:
            eng.model.lm_head.weight.copy_(lm_w.to(dev)); eng.model.norm.weight.copy_(norm_w.to(dev))
        torch.cuda.empty_cache()
        vram = torch.cuda.memory_allocated() / (1024 ** 3)
        eng.model(prompt, ForwardContext(True, torch.arange(L_acc, device=dev), torch.arange(L_acc, dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc], dtype=torch.int32, device=dev), L_acc, eng.kv_cache, [0, L_acc]))
        logits_map[tag] = eng.model(tok_a, ForwardContext(False, torch.tensor([L_acc], device=dev), torch.tensor([L_acc], dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc + 1], dtype=torch.int32, device=dev), L_acc + 1, eng.kv_cache))
        eng.kv_cache.kv_latent.normal_(std=0.02); eng.kv_cache.k_rope.normal_(std=0.02); eng.kv_cache.index_k.normal_(std=0.02)
        tok, x, bt, pos, slot, slen = _make_decode_inputs(eng, 1, L)
        def _run_dsa():
            ctx = ForwardContext(False, pos, slot, bt, slen, L, eng.kv_cache)
            h = x
            for lyr in eng.model.layers:
                h = lyr.attn(lyr.attn_norm(h), ctx, eng.model.rope_mla, eng.model.rope_idx)
            return h
        ms_dsa = time_graph_ms(_run_dsa) / 3.0
        ms_full = time_graph_ms(lambda: eng.model(tok, ForwardContext(False, pos, slot, bt, slen, L, eng.kv_cache)))
        results[tag] = (vram, ms_dsa, ms_full)
        del eng
        torch.cuda.empty_cache()

    (vb, db, fb), (vf, df, ff) = results["BF16 (S7)"], results["FP8 (S8)"]
    dl, kl, ok = accuracy_check(logits_map["BF16 (S7)"], logits_map["FP8 (S8)"])
    print(f"\n=== [FP8-2] REAL V3.2 3L BF16 (S7) vs Native FP8 W8A16 (S8) (B=1, L={L}, CUDA Graph) ===")
    print(f"  VRAM      : {vb:.2f} GB -> {vf:.2f} GB (-{(1 - vf/vb)*100:.1f}%)")
    print(f"  Pure DSA  : {db:.3f} ms/L -> {df:.3f} ms/L ({1/(df*1e-3):.1f} tok/s/L, {db/df:.2f}x)")
    print(f"  Full 3L   : {fb:.3f} ms   -> {ff:.3f} ms   ({1/(ff*1e-3):.1f} tok/s,   {fb/ff:.2f}x)")
    print(f"  Accuracy  : |dLogL|={dl:.6f}, KL={kl:.6f} [{ok}]")


@torch.inference_mode()
def suite_pytorch():
    dev = torch.device("cuda")
    def pt_topk(qn, qr, kv, kr, bt, tk, scale):
        s = tk.long()
        kl, kp = kv[bt.gather(1, s // 16), s % 16], kr[bt.gather(1, s // 16), s % 16]
        sc = (torch.einsum("bhc,bkc->bhk", qn.float(), kl.float()) + torch.einsum("bhr,bkr->bhk", qr.float(), kp.float())) * scale
        return torch.einsum("bhk,bkc->bhc", torch.softmax(sc, -1), kl.float()).to(qn.dtype)

    compiled = torch.compile(pt_topk, mode="reduce-overhead")
    for h, dt in [(16, torch.float16), (128, torch.bfloat16)]:
        print(f"\n=== [PyTorch] Kernel vs SDPA & torch.compile(RO) (B=1, H={h}, K=2048) ===")
        print(f"{'SeqLen':>7s} | {'SDPA Full':>10s} | {'compile(RO)':>11s} | {'nano+Graph':>10s} | {'vs compile':>10s} | {'vs SDPA':>8s}")
        for L in (4096, 16384, 65536):
            qf = torch.randn(1, h, 1, 192, device=dev, dtype=dt) * 0.05
            kf = torch.randn(1, h, L, 192, device=dev, dtype=dt) * 0.05
            vf = torch.randn(1, h, L, 192, device=dev, dtype=dt) * 0.05
            t_sdpa = time_ms(lambda: F.scaled_dot_product_attention(qf, kf, vf, scale=192 ** -0.5))
            del qf, kf, vf
            kv = torch.randn(L // 16 + 2, 16, 512, device=dev, dtype=dt) * 0.05
            kr = torch.randn(L // 16 + 2, 16, 64, device=dev, dtype=dt) * 0.05
            qn, qr = torch.randn(1, h, 512, device=dev, dtype=dt) * 0.05, torch.randn(1, h, 64, device=dev, dtype=dt) * 0.05
            bt = torch.arange(L // 16, device=dev, dtype=torch.int32).unsqueeze(0)
            sl = torch.tensor([L], device=dev, dtype=torch.int32)
            tk = torch.randint(0, L, (1, 2048), device=dev, dtype=torch.int32)
            t_cmp = time_ms(lambda: compiled(qn, qr, kv, kr, bt, tk, 192 ** -0.5), warmup=5, iters=40)
            t_nano = time_graph_ms(lambda: dsa_sparse_decode(qn, qr, kv, kr, bt, tk, sl, 192 ** -0.5))
            print(f"{L:7d} | {t_sdpa:8.4f}ms | {t_cmp:9.4f}ms | {t_nano:8.4f}ms | {t_cmp/t_nano:9.2f}x | {t_sdpa/t_nano:7.2f}x")


@torch.inference_mode()
def suite_bandwidth():
    dev = torch.device("cuda")
    flush = torch.empty((160 * 1024 * 1024 // 4,), device=dev, dtype=torch.float32)

    def cold_ms(fn, iters=25):
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            flush.zero_()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return sorted(ts)[iters // 2]

    a = torch.empty((256 * 1024 * 1024 // 4,), device=dev, dtype=torch.float32)
    b = torch.empty_like(a)
    ceil_bw = (2 * a.numel() * 4 / 1e9) / (cold_ms(lambda: b.copy_(a), 15) * 1e-3)
    del a, b
    print(f"\n=== [Bandwidth] Cold-L2 HBM Saturation (Peak={PEAK_BW:.0f} GB/s, CopyCeiling={ceil_bw:.1f} GB/s) ===")
    print(f"{'H':>4s} | {'Batch':>5s} | {'ActiveKV(MB)':>12s} | {'Cold(ms)':>9s} | {'EffBW(GB/s)':>11s} | {'%Peak':>6s} | {'%Ceil':>6s}")
    for h, dt in [(16, torch.float16), (128, torch.bfloat16)]:
        for bsz in (1, 8, 32, 64):
            L, K = 4096, 2048
            kv = torch.randn((L // 16) * bsz + 4, 16, 512, device=dev, dtype=dt) * 0.05
            kr = torch.randn((L // 16) * bsz + 4, 16, 64, device=dev, dtype=dt) * 0.05
            qn, qr = torch.randn(bsz, h, 512, device=dev, dtype=dt) * 0.05, torch.randn(bsz, h, 64, device=dev, dtype=dt) * 0.05
            bt = torch.arange(bsz * (L // 16), device=dev, dtype=torch.int32).view(bsz, -1)
            sl = torch.full((bsz,), L, device=dev, dtype=torch.int32)
            tk = torch.arange(K, device=dev, dtype=torch.int32).unsqueeze(0).expand(bsz, -1).contiguous()
            bio = bsz * (K * 576 * 2 + h * 1088 * 2)
            ms = cold_ms(lambda: dsa_sparse_decode(qn, qr, kv, kr, bt, tk, sl, 192 ** -0.5))
            bw = (bio / 1e9) / (ms * 1e-3)
            print(f"{h:4d} | {bsz:5d} | {bio/1e6:12.1f} | {ms:9.4f} | {bw:11.1f} | {bw/PEAK_BW*100:5.1f}% | {bw/ceil_bw*100:5.1f}%")
            del kv, kr, qn, qr, bt, sl, tk


@torch.inference_mode()
def suite_e2e(layers: int = 12):
    torch.manual_seed(42)
    eng = NanoDSAEngine(ModelConfig(num_layers=layers), EngineConfig(block_size=16, num_blocks=2048, max_batch_size=16, max_num_batched_tokens=8192, use_cuda_graph=False, allocate_all_index_k=True), device="cuda")
    shared = torch.randint(10, 1000, (512,)).tolist()
    prompts = [shared + torch.randint(10, 1000, (512,)).tolist() for _ in range(4)]

    print(f"\n=== [E2E] {layers}L Continuous Batching (B=4, Prompt=1024, Gen=32) ===")
    print(f"{'Mode':22s} | {'TTFT(ms)':>9s} | {'TPOT(ms)':>9s} | {'Dec tok/s':>10s} | {'vs Exp':>7s}")
    base = None
    for mode, use_g, label in [(AttnMode.EXPANDED_MASKED, False, "expanded_masked"), (AttnMode.ABSORBED_SPLITK, False, "absorbed_splitk"), (AttnMode.ABSORBED_SPLITK, True, "splitk + cudagraph")]:
        eng.attn_mode = mode
        eng.graph_runner = BucketedCUDAGraphRunner(eng.model, eng.kv_cache, eng.engine_cfg) if use_g else None
        eng.generate(prompts, SamplingParams(max_tokens=2))
        torch.cuda.synchronize()
        seqs = [eng.add_request(p, SamplingParams(max_tokens=32)) for p in prompts]
        t0 = time.perf_counter(); eng.step(); torch.cuda.synchronize(); ttft = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter(); steps = 0
        while eng.scheduler.has_unfinished():
            eng.step(); steps += 1
        torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t1) * 1e3
        tpot = dec_ms / max(steps, 1)
        base = base or tpot
        print(f"{label:22s} | {ttft:9.2f} | {tpot:9.2f} | {(4*steps)/(dec_ms*1e-3):10.1f} | {base/tpot:6.2f}x")


@torch.inference_mode()
def suite_cuda(ckpt_dir: str, L: int = 16384):
    assert has_cuda_ops(), "CUDA C++ extension failed to compile (requires nvcc)."
    dev = torch.device("cuda")
    print("\n=== [CUDA-1] fast_topk (CUDA 8-bit Radix-Histogram) vs PyTorch topk (K=2048, CUDA Graph) ===")
    print(f"{'Shape (B,L)':>14s} | {'PyTorch(us)':>11s} | {'CUDA C++(us)':>12s} | {'Speedup':>8s}")
    for bsz, seq_l in [(1, 4096), (1, 16384), (1, 65536), (8, 16384)]:
        sc = torch.randn(bsz, seq_l, device=dev, dtype=torch.float32)
        t_pt = time_graph_ms(lambda: fast_topk(sc, 2048, use_cuda_ext=False)) * 1e3
        t_cu = time_graph_ms(lambda: fast_topk(sc, 2048, use_cuda_ext=True)) * 1e3
        print(f"{f'({bsz},{seq_l})':>14s} | {t_pt:11.2f} | {t_cu:12.2f} | {t_pt/t_cu:7.2f}x")

    print("\n=== [CUDA-2] fused_rmsnorm (reg-cached vec8 CUDA) vs PyTorch RMSNorm (D=7168, BF16, CUDA Graph) ===")
    print(f"{'Shape (B,D)':>14s} | {'PyTorch(us)':>11s} | {'CUDA C++(us)':>12s} | {'Speedup':>8s}")
    for bsz in (1, 8, 64):
        x = torch.randn(bsz, 7168, device=dev, dtype=torch.bfloat16)
        w = torch.randn(7168, device=dev, dtype=torch.bfloat16)
        t_pt = time_graph_ms(lambda: fused_rmsnorm(x, w, 1e-6, use_cuda_ext=False)) * 1e3
        t_cu = time_graph_ms(lambda: fused_rmsnorm(x, w, 1e-6, use_cuda_ext=True)) * 1e3
        print(f"{f'({bsz},7168)':>14s} | {t_pt:11.2f} | {t_cu:12.2f} | {t_pt/t_cu:7.2f}x")

    print("\n=== [CUDA-3] fused_rope & FP8 kv_b_proj absorb (H=128, BF16, CUDA Graph) ===")
    from nano_dsa.model import RotaryEmbedding
    rope = RotaryEmbedding(64, 32768).to(dev)
    pos1 = torch.tensor([16383], device=dev)
    xr = torch.randn(1, 128, 64, device=dev, dtype=torch.bfloat16)
    tr_pt = time_graph_ms(lambda: fused_rope(xr, rope.cos, rope.sin, pos1, True, use_cuda_ext=False)) * 1e3
    tr_cu = time_graph_ms(lambda: fused_rope(xr, rope.cos, rope.sin, pos1, True, use_cuda_ext=True)) * 1e3
    print(f"  RoPE (1,128,64)  : PyTorch = {tr_pt:6.2f} us -> CUDA = {tr_cu:6.2f} us  [{tr_pt/tr_cu:.2f}x]")

    kvf = (torch.randn(128 * 256, 512, device=dev) * 0.3).to(torch.float8_e4m3fn)
    kvs = torch.rand(256, 4, device=dev, dtype=torch.float32) * 0.05 + 0.01
    kvb = dequant_fp8_block(kvf, kvs, dtype=torch.bfloat16).view(128, 256, 512)
    wuk, wuv_t = kvb[:, :128, :].contiguous(), kvb[:, 128:, :].transpose(1, 2).contiguous()
    qn1, ol1 = torch.randn(1, 128, 128, device=dev, dtype=torch.bfloat16), torch.randn(1, 128, 512, device=dev, dtype=torch.bfloat16)
    tq_bf = time_graph_ms(lambda: torch.bmm(qn1.transpose(0, 1), wuk).transpose(0, 1)) * 1e3
    tq_fp = time_graph_ms(lambda: fp8_absorb_q(qn1, kvf, kvs)) * 1e3
    to_bf = time_graph_ms(lambda: torch.bmm(ol1.transpose(0, 1), wuv_t).transpose(0, 1)) * 1e3
    to_fp = time_graph_ms(lambda: fp8_absorb_o(ol1, kvf, kvs)) * 1e3
    print(f"  Absorb Q (W_uk)  : BF16 bmm = {tq_bf:6.2f} us -> FP8 CUDA = {tq_fp:6.2f} us  [{tq_bf/tq_fp:.2f}x]")
    print(f"  Absorb O (W_uv)  : BF16 bmm = {to_bf:6.2f} us -> FP8 CUDA = {to_fp:6.2f} us  [{to_bf/to_fp:.2f}x]")

    print("\n=== [CUDA-4] CUDA vec16 FP8 GEMV vs cuBLAS BF16 (B=1, CUDA Graph) ===")
    print(f"{'Layer':12s} | {'BF16(us)':>9s} | {'CUDA FP8':>10s} | {'EffBW':>10s} | {'vs BF16':>8s}")
    for name, n, k in [("qkv_a_proj", 2112, 7168), ("q_b_proj", 24576, 1536), ("o_proj", 7168, 16384), ("ffn_gate", 18432, 7168), ("ffn_down", 7168, 18432)]:
        x1 = torch.randn(1, k, device=dev, dtype=torch.bfloat16) * 0.1
        wf = (torch.randn(n, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
        ws = torch.rand((n + 127) // 128, (k + 127) // 128, device=dev, dtype=torch.float32) * 0.05 + 0.01
        wb = dequant_fp8_block(wf, ws, dtype=torch.bfloat16)
        t_bf = time_graph_ms(lambda: F.linear(x1, wb)) * 1e3
        t_cu = time_graph_ms(lambda: fp8_block_linear(x1, wf, ws)) * 1e3
        bw = (n * k / 1e9) / (t_cu * 1e-6)
        print(f"{name:12s} | {t_bf:9.2f} | {t_cu:8.2f}us | {bw:7.1f}GB/s | {t_bf/t_cu:7.2f}x")

    # End-to-end S10 on real DeepSeek-V3.2 3L (all weights FP8 + all 6 CUDA C++ ops)
    eng = _load_v32(ckpt_dir, num_blocks=1100, keep_fp8=True)
    eng.kv_cache.kv_latent.normal_(std=0.02); eng.kv_cache.k_rope.normal_(std=0.02); eng.kv_cache.index_k.normal_(std=0.02)
    tok, x, bt, pos, slot, slen = _make_decode_inputs(eng, 1, L)

    def run_dsa():
        ctx = ForwardContext(False, pos, slot, bt, slen, L, eng.kv_cache, use_cuda_ops=True)
        h = x
        for lyr in eng.model.layers:
            h = lyr.attn(lyr.attn_norm(h, use_cuda_ext=True), ctx, eng.model.rope_mla, eng.model.rope_idx)
        return h

    ms_s10 = time_graph_ms(run_dsa) / 3.0
    ms_full = time_graph_ms(lambda: eng.model(tok, ForwardContext(False, pos, slot, bt, slen, L, eng.kv_cache, use_cuda_ops=True)))
    print(f"\n=== [CUDA-5] REAL V3.2 3L S10 Speed-of-Light (All-FP8 + All-6 CUDA C++ Ops, B=1, L={L}) ===")
    print(f"  S10 Pure DSA Attention : {ms_s10:.3f} ms/L ({1/(ms_s10*1e-3):.1f} tok/s/L)  [SOL floor ~0.214 ms/L -> {0.214/ms_s10*100:.1f}% of SOL!]")
    print(f"  S10 Full 3L (DSA+FFN)  : {ms_full:.3f} ms   ({1/(ms_full*1e-3):.1f} tok/s)")


@torch.inference_mode()
def suite_e2e_opt(ckpt_dir: str, L: int = 16384):
    """Benchmark Priority 1+2+3 E2E optimizations on real DeepSeek-V3.2 3L weights."""
    dev = torch.device("cuda")
    print("\n=== [E2E-1] Multi-Row CUDA fp8_gemv (M=1..8) vs cuBLAS BF16 (ffn_gate_up: 36864x7168, CUDA Graph) ===")
    print(f"{'M (rows)':>8s} | {'BF16(us)':>9s} | {'CUDA FP8':>10s} | {'Speedup':>8s} | {'EffBW':>10s} | {'tok/s':>9s}")
    n, k = 36864, 7168
    wf = (torch.randn(n, k, device=dev) * 0.4).to(torch.float8_e4m3fn)
    ws = torch.rand(n // 128, k // 128, device=dev, dtype=torch.float32) * 0.05 + 0.01
    wb = dequant_fp8_block(wf, ws, dtype=torch.bfloat16)
    for m in (1, 2, 4, 8):
        xm = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.1
        tb = time_graph_ms(lambda: F.linear(xm, wb)) * 1e3
        tf = time_graph_ms(lambda: fp8_block_linear(xm, wf, ws)) * 1e3
        bw = ((n * k + m * (k + n) * 2) / 1e9) / (tf * 1e-6)
        print(f"{m:8d} | {tb:9.2f} | {tf:8.2f}us | {tb/tf:7.2f}x | {bw:7.1f}GB/s | {m/(tf*1e-6):9.0f}")
    del wf, ws, wb

    print("\n=== [E2E-2] Fused Add+RMSNorm & Fused SwiGLU vs PyTorch (B=1, CUDA Graph) ===")
    x = torch.randn(1, 7168, device=dev, dtype=torch.bfloat16)
    r = torch.randn(1, 7168, device=dev, dtype=torch.bfloat16)
    w = torch.randn(7168, device=dev, dtype=torch.bfloat16)
    t_ar_pt = time_graph_ms(lambda: fused_rmsnorm(x + r, w, 1e-6, use_cuda_ext=False)) * 1e3
    t_ar_cu = time_graph_ms(lambda: fused_add_rmsnorm(x, r, w, 1e-6, use_cuda_ext=True)) * 1e3
    gu = torch.randn(1, 36864, device=dev, dtype=torch.bfloat16)
    t_sw_pt = time_graph_ms(lambda: fused_swiglu(gu, use_cuda_ext=False)) * 1e3
    t_sw_cu = time_graph_ms(lambda: fused_swiglu(gu, use_cuda_ext=True)) * 1e3
    print(f"  Add+RMSNorm (1,7168) : PyTorch = {t_ar_pt:6.2f} us -> CUDA = {t_ar_cu:6.2f} us  [{t_ar_pt/t_ar_cu:.2f}x]")
    print(f"  SwiGLU      (1,18432): PyTorch = {t_sw_pt:6.2f} us -> CUDA = {t_sw_cu:6.2f} us  [{t_sw_pt/t_sw_cu:.2f}x]")

    print(f"\n=== [E2E-3] REAL V3.2 3L Full E2E Progression (B=1, L={L}, CUDA Graph) + Accuracy Check ===")
    torch.manual_seed(42)
    L_acc = 512
    prompt = torch.randint(100, 50000, (L_acc,), device=dev)
    tok_a = torch.randint(100, 50000, (1,), device=dev)
    bt_a = torch.arange(L_acc // 16 + 2, dtype=torch.int32, device=dev).unsqueeze(0)

    # Reference BF16 logits
    eng_ref = _load_v32(ckpt_dir, num_blocks=1100, keep_fp8=False, kv_dtype="auto", fp8_lm_head=False)
    lm_w, norm_w = eng_ref.model.lm_head.weight.detach().cpu().clone(), eng_ref.model.norm.weight.detach().cpu().clone()
    eng_ref.model(prompt, ForwardContext(True, torch.arange(L_acc, device=dev), torch.arange(L_acc, dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc], dtype=torch.int32, device=dev), L_acc, eng_ref.kv_cache, [0, L_acc]))
    ref_logits = eng_ref.model(tok_a, ForwardContext(False, torch.tensor([L_acc], device=dev), torch.tensor([L_acc], dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc + 1], dtype=torch.int32, device=dev), L_acc + 1, eng_ref.kv_cache))
    del eng_ref
    torch.cuda.empty_cache()

    print(f"{'Config':34s} | {'3L(ms)':>7s} | {'tok/s':>7s} | {'KV(MB)':>7s} | {'|dLogL|':>8s} | {'KL':>8s} | {'Check':>5s}")
    configs = [
        ("S11a: FP8 + FusedAddNorm/SwiGLU", "auto", False),
        ("S11b: + FP8 KV Cache (E4M3)", "fp8", False),
        ("S11c: + FP8 lm_head (Full FP8)", "fp8", True),
    ]
    for label, kv_dt, fp8_head in configs:
        eng = _load_v32(ckpt_dir, num_blocks=1100, keep_fp8=True, kv_dtype=kv_dt, fp8_lm_head=False)
        eng.model.lm_head.weight.copy_(lm_w.to(dev))
        eng.model.norm.weight.copy_(norm_w.to(dev))
        if fp8_head:
            quantize_lm_head_fp8(eng.model)
        eng.model(prompt, ForwardContext(True, torch.arange(L_acc, device=dev), torch.arange(L_acc, dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc], dtype=torch.int32, device=dev), L_acc, eng.kv_cache, [0, L_acc]))
        opt_logits = eng.model(tok_a, ForwardContext(False, torch.tensor([L_acc], device=dev), torch.tensor([L_acc], dtype=torch.int32, device=dev), bt_a, torch.tensor([L_acc + 1], dtype=torch.int32, device=dev), L_acc + 1, eng.kv_cache))
        dl, kl, ok = accuracy_check(ref_logits, opt_logits)

        if kv_dt == "auto":
            eng.kv_cache.kv_latent.normal_(std=0.02); eng.kv_cache.index_k.normal_(std=0.02)
        eng.kv_cache.k_rope.normal_(std=0.02)
        tok, _, bt, pos, slot, slen = _make_decode_inputs(eng, 1, L)
        ms = time_graph_ms(lambda: eng.model(tok, ForwardContext(False, pos, slot, bt, slen, L, eng.kv_cache)))
        kv_mb = eng.kv_cache.memory_bytes() / (1024 ** 2)
        print(f"{label:34s} | {ms:7.3f} | {1/(ms*1e-3):7.1f} | {kv_mb:7.1f} | {dl:8.5f} | {kl:8.5f} | {ok:>5s}")

        if fp8_head:
            # Measure MTP Multi-Token Verification (Q=1,2,4,8) + Long-Context Flash-DSA Prefill & Prefix-Cache Skip!
            print(f"\n=== [E2E-4] MTP / Speculative Verification Scaling (REAL V3.2 3L Full FP8, L={L}, CUDA Graph) ===")
            print(f"{'Q (tokens/step)':>15s} | {'Step(ms)':>9s} | {'Max tok/s':>10s} | {'vs Q=1':>7s}")
            base_q1 = None
            for q in (1, 2, 4, 8):
                q_tok = torch.randint(100, 50000, (q,), device=dev)
                q_pos = torch.arange(L - q, L, dtype=torch.long, device=dev)
                q_slot = torch.arange(L - q, L, dtype=torch.int32, device=dev)
                q_slen = torch.tensor([L], dtype=torch.int32, device=dev)
                ms_q = time_graph_ms(lambda: eng.model(q_tok, ForwardContext(True, q_pos, q_slot, bt, q_slen, L, eng.kv_cache, [0, q])))
                base_q1 = base_q1 or ms_q
                print(f"{q:15d} | {ms_q:9.3f} | {q/(ms_q*1e-3):10.1f} | {(q*base_q1)/ms_q:6.2f}x")

            print("\n=== [E2E-5] Chunked Flash-DSA Prefill + Prefix-Cache Skip TTFT (REAL V3.2 3L Full FP8) ===")
            for Lp in (2048, 8192):
                p_tok = torch.randint(100, 50000, (Lp,), device=dev)
                bt_p = torch.arange(Lp // 16 + 2, dtype=torch.int32, device=dev).unsqueeze(0)
                pos_full = torch.arange(Lp, device=dev)
                slot_full = torch.arange(Lp, dtype=torch.int32, device=dev)
                slen_p = torch.tensor([Lp], dtype=torch.int32, device=dev)
                t_cold = time_ms(lambda: eng.model(p_tok, ForwardContext(True, pos_full, slot_full, bt_p, slen_p, Lp, eng.kv_cache, [0, Lp])), warmup=2, iters=5)
                skip = int(Lp * 0.9)
                t_warm = time_ms(lambda: eng.model(p_tok[skip:], ForwardContext(True, pos_full[skip:], slot_full[skip:], bt_p, slen_p, Lp, eng.kv_cache, [0, Lp - skip])), warmup=2, iters=5)
                print(f"  Prompt L={Lp:5d} | Cold Flash-DSA Prefill = {t_cold:7.2f} ms | 90% Prefix-Hit = {t_warm:6.2f} ms  [{t_cold/t_warm:.2f}x TTFT speedup]")
        del eng
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="all", choices=["all", "ablation", "fp8", "cuda", "pytorch", "bandwidth", "e2e", "e2e_opt"])
    p.add_argument("--ckpt-dir", default="/root/autodl-tmp/deepseek-v32-partial")
    p.add_argument("--long-ctx", type=int, default=16384)
    args = p.parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    if args.suite in ("all", "ablation"): suite_ablation(args.ckpt_dir, args.long_ctx)
    if args.suite in ("all", "fp8"): suite_fp8(args.ckpt_dir, args.long_ctx)
    if args.suite in ("all", "cuda"): suite_cuda(args.ckpt_dir, args.long_ctx)
    if args.suite in ("all", "e2e_opt"): suite_e2e_opt(args.ckpt_dir, args.long_ctx)
    if args.suite in ("all", "pytorch"): suite_pytorch()
    if args.suite in ("all", "bandwidth"): suite_bandwidth()
    if args.suite in ("all", "e2e"): suite_e2e()


if __name__ == "__main__":
    main()
