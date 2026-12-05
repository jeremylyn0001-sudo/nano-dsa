"""Dual-GPU (2x RTX 4090) MoE Expert Parallelism A/B benchmark:
Compares:
  1. dense              (Single-GPU Dense baseline)
  2. padded_ep          (2-GPU Fixed-capacity Padded All-to-All + local loop)
  3. packed_ep_loop     (2-GPU Packed zero-padding All-to-All + local loop)
  4. packed_ep_grouped  (2-GPU Packed zero-padding All-to-All + Triton Grouped GEMM)

Usage:
    torchrun --nproc_per_node=2 benchmarks/bench_moe_ep.py --tokens 2048
"""

import argparse
import os
import torch
import torch.distributed as dist

from nano_dsa.config import ModelConfig
from nano_dsa.moe_ep import MoEEPMode, PackedMoEExpertParallel


def bench_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2048, help="Tokens per rank")
    args = parser.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    dtype = torch.float16

    torch.manual_seed(42)
    cfg = ModelConfig()
    dense = PackedMoEExpertParallel(cfg, mode=MoEEPMode.DENSE).to(dev, dtype).eval()

    # Use distinct inputs per rank for realistic EP traffic, seeded deterministically
    torch.manual_seed(100 + local_rank)
    x = torch.randn(args.tokens, cfg.hidden_size, device=dev, dtype=dtype)
    y_ref = dense(x)

    t_dense = bench_ms(lambda: dense(x))
    dense_tps = args.tokens / (t_dense * 1e-3)  # single-GPU throughput

    if local_rank == 0:
        print(f"GPU: {torch.cuda.get_device_name(0)} x {world} | Tokens/rank={args.tokens} | Experts={cfg.num_routed_experts} (top-{cfg.num_experts_per_tok})")
        print(f"{'Mode':20s} | {'Latency(ms)':>11s} | {'Total tok/s':>12s} | {'vs Padded':>10s} | {'vs 1GPU Dense':>13s} | {'FP16 MaxErr':>11s} | {'Ctrl%':>6s}")
        print(f"{'dense (1 GPU)':20s} | {t_dense:11.3f} | {dense_tps:12.0f} | {'-':>10s} | {'1.00x':>13s} | {'0.0000':>11s} | {'-':>6s}")

    padded_tps = None
    for mode in (MoEEPMode.PADDED_EP, MoEEPMode.PACKED_EP_LOOP, MoEEPMode.PACKED_EP_GROUPED):
        ep = PackedMoEExpertParallel(cfg, mode=mode).to(dev, dtype).eval()
        ep.load_from_dense(dense)
        y = ep(x)
        max_err = (y - y_ref).abs().max().item()
        ms = bench_ms(lambda: ep(x))
        # Measure accurate GPU-side control-plane overhead on an isolated synced pass
        ctrl = "-"
        if "packed" in mode.value:
            ep.profile_control = True
            torch.cuda.synchronize()
            ep(x)
            ep.profile_control = False
            ctrl = f"{ep.last_stats.control_overhead_pct:5.2f}%"
        total_tps = (args.tokens * world) / (ms * 1e-3)
        if mode == MoEEPMode.PADDED_EP:
            padded_tps = total_tps
        vs_padded = f"+{(total_tps/padded_tps - 1)*100:5.1f}%" if padded_tps else "-"
        vs_dense = f"{total_tps/dense_tps:5.2f}x"
        if local_rank == 0:
            print(f"{mode.value:20s} | {ms:11.3f} | {total_tps:12.0f} | {vs_padded:>10s} | {vs_dense:>13s} | {max_err:11.5f} | {ctrl:>6s}")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
