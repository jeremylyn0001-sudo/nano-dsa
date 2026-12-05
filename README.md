# nano-dsa

面向 **DeepSeek-V3.2 稀疏注意力（DSA）** 与 **MoE 专家并行（EP）** 的极简推理引擎（`nano-vllm` 风格，核心引擎约 1,350 行），已在 **RTX 4090 D** 上加载真实 `DeepSeek-V3.2` 官方权重完成全链路精度（`|Δ log-loss| < 1e-2`）与带宽实测。

## 目录结构

```text
nano-dsa/
├── nano_dsa/
│   ├── config.py              # DeepSeek-V2-Lite / V3.2 配置与 IndexShare 跨层调度
│   ├── kv_cache.py            # 前缀哈希分页 BlockManager + 三流分页潜缓存池
│   ├── kernels/
│   │   ├── dsa_decode.py      # Triton 三流 KV 写入 / 分页 Indexer / Top-K 动态 Split-K Flash-Decoding
│   │   ├── fp8_linear.py      # Triton 128×128 分块 FP8 (W8A16) GEMV/GEMM 权重即时反量化（905 GB/s）
│   │   └── grouped_moe.py     # Triton Grouped SwiGLU MoE GEMM
│   ├── model.py               # RMSNorm / RoPE / LightningIndexer / MLA 矩阵吸收 / IndexShare
│   ├── moe_ep.py              # Dense / Padded EP / Packed EP (loop & grouped)
│   ├── weights.py             # DeepSeek-V3.2 按需分片加载器（支持 BF16 与原生 FP8 W8A16）
│   └── engine.py              # Continuous Batching 调度器 + 分桶 CUDA Graph + NanoDSAEngine
├── tests/test_all.py          # 全套精度与端到端单测（覆盖全部 3 类自研 Triton 算子）
└── benchmarks/
    ├── bench_v32.py           # 统一单卡基准入口（ablation / fp8 / pytorch / bandwidth / e2e）
    ├── bench_moe_ep.py        # 双卡 MoE EP 基准（torchrun --nproc_per_node=2）
    └── ABLATION_RESULTS.md    # 4090 D 完整消融数据留档
```

## 快速复现

```bash
pip install -e ".[gpu,dev]"

# 1. 全套精度与端到端单测
pytest -v tests/test_all.py

# 2. 真实 DeepSeek-V3.2 消融 / FP8 W8A16 / PyTorch & torch.compile 对照 / 冷启动带宽 / E2E
python benchmarks/bench_v32.py --suite ablation   # 逐步消融 + |dLogL| & KL < 1e-2
python benchmarks/bench_v32.py --suite fp8        # 原生 FP8 权重重算 (905 GB/s) vs cuBLAS BF16
python benchmarks/bench_v32.py --suite pytorch    # vs PyTorch SDPA & torch.compile(RO)
python benchmarks/bench_v32.py --suite bandwidth  # 160MB L2 Flush 真实显存带宽
python benchmarks/bench_v32.py --suite e2e        # 12L Continuous Batching E2E

# 3. 双卡 MoE EP 基准
torchrun --nproc_per_node=2 benchmarks/bench_moe_ep.py --tokens 2048
```
