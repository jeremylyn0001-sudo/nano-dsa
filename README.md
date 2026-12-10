# nano-dsa

面向 **DeepSeek-V3.2 稀疏注意力（DSA）**、**MoE 专家并行（EP）** 与 **多租户高并发 MaaS 推理服务** 的极简、高性能推理引擎（`nano-vllm` 风格，无外部推理框架封装）。

除原有 RTX 4090 D 真实 `DeepSeek-V3.2`（671B）底层引擎优化外，现已内置完整的 **MaaS 多租户服务层**（`kv_cache.py` / `scheduler.py` / `prefix_cache.py` / `router.py` / `serving.py`），并在 **RTX 5090（32 GB）** 上基于 **3 Dense + 1 MoE（`deepseek_v32_serving`, 峰值显存 16.8 GB）** 完成全量并发、峰谷潮汐与多副本故障容错实测。

---

## MaaS 多租户高并发服务层亮点（RTX 5090 实测）

| 模块 / 能力 | 对标论文 / 工业机制 | RTX 5090（3D+1M）实测收益 | 复现脚本 |
| :--- | :--- | :--- | :--- |
| **租户隔离 $O(1)$ LRU Prefix Cache** | vLLM APC / Claude Code & Codex 租户隔离前缀缓存 | `L=4096, 85% 前缀` 稳态多轮 TTFT **5.57×**（`172.8 → 31.0 ms`）；紧池并发准入 **1.43×** | `benchmarks/bench_prefix_multitenant.py` |
| **多租户 VTC 公平 + 峰谷潮汐调度** | VTC (OSDI '24) / Sarathi-Serve / DeepSeek 错峰 Backfill / Mooncake 早拒 | 轻租户 TTFT P99 **17.96×**（`1310.5 → 73.0 ms`）；在线 TPOT P99 **3.63×**；Decode 吞吐 **2.58×** | `benchmarks/bench_tidal_multitenant.py` |
| **分级前缀缓存（L1 HBM + L2 CPU）** | Mooncake / LMCache / SGLang HiCache + Scan-Resistant SLRU & TTL Pinning | 6 租户高压 + Batch 扫描下稳态前缀 100% 命中，稳态 TTFT **3.75×**（`113.2 → 30.2 ms`） | `benchmarks/bench_prefix_hierarchy.py` |
| **多副本 Prefix-Aware 路由与容错** | SGLang Router / Preble / vLLM-Omni 优雅降级 | 4 副本全局前缀命中率 **10.5% → 63.3%**，稳态 TTFT **3.62×**；单副本宕机 **0 失败**自动摘除 | `benchmarks/bench_router_multireplica.py` |
| **异步流式 + 负载感知投机 Harness** | vLLM AsyncEngine / EAGLE-Harness 峰谷动态开关 + Prometheus `/metrics` | 低谷（`B=1`）自动开 MTP 提速 **2.73×**；高峰（`B=8`+断连）切连续批处理吞吐 **2.96×**（**0 KV 泄漏**） | `benchmarks/bench_async_harness.py` |
| **全链路 4 阶段压测与并发问题复盘** | 4 副本 + 峰谷潮汐 + 断连 + 高峰宕机故障注入 | 交互可用性 **94.4% → 100.0%**，前缀命中 **5.1×**，**0 KV 泄漏**；复盘并修复 3 个真实并发 Bug | [MAAS_STRESS_REPORT.md](benchmarks/MAAS_STRESS_REPORT.md) |

---

## 底层引擎核心亮点（RTX 4090 D 实测）

- **极致显存压缩**：三流分页潜缓存（`kv_latent` + `k_rope` + `index_k`）在 DeepSeek-V3.2（128 heads）上将主 KV 从 `81,920 B` 压至 **`1,152 B/token/layer`（-98.6%，71.1×）**；在 `B=8, L=16K` 时，PyTorch 原生展开 KV（>36 GB）在 48 GB 4090 D 上直接 OOM，而 `nano-dsa` 仅占 **0.45 GB** 稳跑 **11,237 tok/s/层**。
- **手写 Triton 算子全面超越 PyTorch 2.8 原生与 `torch.compile`**：
  - 稀疏分页动态 Split-K Flash-Decoding 算子（`K=2048`）：相比 `torch.compile(mode="reduce-overhead")` 提速 **3.02× ~ 15.06×**，相比 PyTorch SDPA Full 提速 **16.4× ~ 234×**；`nsys` 实测单核中位仅 **`21.4 μs`**，冷 L2 Flush 有效带宽达 **`671 GB/s`**（实测 Copy 上限的 71.7%）。
  - 原生 `128×128` 分块 **FP8 权重即时反量化重算（CUDA C++ `vec16` GEMV + Triton GEMM）**：在真实 V3.2 大权重矩阵上直接跑出 **`965.4 GB/s`**（达 4090 D 理论峰值 `1,008 GB/s` 的 **95.8%**！），较 cuBLAS BF16 提速 **2.11× ~ 3.35×**（Eager 达 **6.18×**），较 CUTLASS BF16（`B=8`）提速 **1.80×**。
- **端到端冲顶硬件物理光速（82.9% SOL）**：真实 V3.2 3 层 DSA 从展开基线 `10.18 ms/层` 压到 **`0.258 ms/层`（3,875.4 tok/s/层，39.5× 提速，相对 PyTorch HF+SDPA 8.46×，相对 `torch.compile(RO)` 8.09×，已达硬件绝对光速下限 `0.214 ms/层` 的 82.9%）**；完整 3 层 Block（DSA + Dense FFN）压到 **`3.928 ms`（扣掉 `lm_head` 后每完整 671B 尺寸层仅 `0.616 ms`）**，对数损失偏差 **`|Δ log-loss| = 0.000043`**、**`KL = 0.000005`**。
- **Profiling 驱动 8 大 CUDA C++ 极速算子**：单文件扩展 [dsa_ops.cu](nano_dsa/kernels/csrc/dsa_ops.cu) 集中实现 8-bit Radix `fast_topk`（**4.02×**）、`fused_rmsnorm`（**5.94×**）、单趟 `fused_add_rmsnorm`（**2.76×**）、128-bit `fused_swiglu`（**1.73×**）、零拷贝 strided `fused_rope`（**3.43×**）、Multi-Row `M=1..8` `fp8_gemv`（**972.5 GB/s = 96.5% 理论峰值**）及原生 FP8 `kv_b_proj` 矩阵吸收 `fp8_absorb_q/o`（**3.10×**）；`nsys` 剖析显示全图 **97.3%** 的 GPU 时间全部落在自研 CUDA/Triton 核内。
- **全链路 E2E 优化（Prefill + FP8 KV + 投机解码）**：
  - **Chunked Paged Flash-DSA Prefill + Prefix-Cache 跳过重算**：彻底消除 $O(L^2)$ 显存，真实 V3.2 3L 在 `L=8192` 下 90% 前缀命中 TTFT 加速 **12.67×**（`1201 ms → 94.8 ms`）；
  - **FP8 E4M3 KV Cache + `1×128` Per-Row FP8 `lm_head`**：KV 显存再省 **-44.9%**，真实 V3.2 3L 全模型降至 **`3.322 ms`（301.0 tok/s）**，且严格通过精度红线（`|Δ log-loss| = 0.00022`, `KL = 0.00011`）；
  - **MTP / 投机解码多 Token 验证**（复用 Multi-Row `fp8_gemv` 与 Paged Causal Flash-DSA）：`Q=4` 单步仅 **`3.490 ms`**（峰值 **1,146 tok/s，3.54×**），`Q=8` 达 **1,957 tok/s（6.05×）**，突破单 token 显存带宽物理墙；
  - **CUDA Graph 内置 GPU 贪心采样 + Pinned Staging**：12L Continuous Batching (`B=4, L=1024`) TPOT 压至 **`16.81 ms`（238.0 tok/s）**。

---

## 设计思路与架构演进

本项目沿着 **“先消显存与计算复杂度 → 再打满 SM 与 L2/HBM 带宽 → 再消主机发射气泡 → 最后击穿 BF16 权重带宽墙”** 四阶段系统优化思路设计：

```text
Input Tokens
   │
   ▼
[Continuous Batching Scheduler + 前缀哈希分页 BlockManager]
   │
   ▼  (静态输入池 + 分桶 Bucketed CUDA Graph 捕获/回放，零发射气泡)
┌─────────────────────────────────────────────────────────────────────┐
│ DeepSeek-V3.2 DSA Layer (native 128×128 FP8 W8A16 + Matrix Absorb) │
│                                                                     │
│  1. Fused FP8 qkv_a_proj ──► c_q, kv_latent (512), k_rope (64)      │
│  2. Lightning Indexer (F,S,S,S IndexShare 跨层复用，省 ~73% 打分)    │
│     └─ Triton 分页打分核 (7.4 μs) ──► Top-K (K=2048) 索引            │
│  3. ThreeStreamKVCache: 融合写入 (kv_latent, k_rope, index_k)       │
│  4. 预打包连续 cuBLAS bmm 矩阵吸收: q_abs = q_nope @ W_uk           │
│  5. Triton Top-K 稀疏分页动态 Split-K Flash-Decoding (21.4 μs)      │
│     • BF16/FP16 mid_out + 1×SM 切分（中间缓冲流量 -75%）             │
│     • Grid 重排 (head_groups, splits, batch) 共享 72MB L2 Cache     │
│  6. 预打包 bmm 还原 + FP8 o_proj (752~833 GB/s)                     │
└─────────────────────────────────────────────────────────────────────┘
   │
   ▼
[Dense SwiGLU FFN (FP8 W8A16: 905 GB/s) / Packed MoE EP + Triton Grouped GEMM]
```

### 1. 三流分页潜缓存 + 矩阵吸收 + 跨层 IndexShare
- **问题**：原生 KV 缓存展开存储 128 个头的 K/V（`81,920 B/tok/layer`），且参考实现采用“全量注意力 + `-inf` 掩码”导致 Decode 每步重复解压历史 KV（`nsys` 实测仅 `kv_b_proj` 解压就占 `3.62 ms/层`）。
- **设计**：
  - 将缓存拆为物理分离的三流分页池 `(kv_latent[512], k_rope[64], index_k[128])`，由前缀哈希 `BlockManager` 统一分页管理；
  - Decode 阶段利用恒等式 $q_{\text{nope}}(c_{kv} W_{uk}^T)^T = (q_{\text{nope}} W_{uk}) c_{kv}^T$ 做严格等价的**矩阵吸收**，避免历史 KV 解压，并启动时一次性预打包连续 `_w_uk / _w_uv_t` 走 `torch.bmm` + 融合 `qkv_a_proj`（消除非连续切片拷贝，纯代数优化白捡 **10%~13%** 提速）；
  - 结合 **IndexShare（`F, S, S, S`）**，仅 Producer 层分配 `index_k` 池并执行 Lightning Indexer，后续 3 层直接复用 Top-K 索引，78 层配置下削减 **73.1%** 索引打分开销。

### 2. Triton 稀疏分页动态 Split-K Flash-Decoding（面向 Ada SM89 微架构调优）
- **问题**：单序列 Decode（`B=1`）不切分 KV 时，Grid 块数远小于 GPU SM 数（4090 D 为 114 SM），且 PyTorch 原生实现必须先 Gather 连续张量再算注意力。
- **设计**：
  - 在 Triton 内核中直接按 `topk_indices` 查 `block_table` 读取分页潜向量并完成 `tl.dot` + 在线 Softmax，彻底消除中间 HBM Gather；
  - **砍 75% 中间缓冲流量**：`mid_out` 改用 BF16/FP16 存储（`mid_lse` 与累加器保持 FP32 无损），切分策略改为精准 `1×SM`，高并发（`B≥16`）自动退化为 `splits=1` 跳过 Stage 2；
  - **Grid 重排 `(head_groups, splits, batch)`**：让同一序列的 8 组 Head Group 并发共享 4090 D 的 72 MB L2 Cache；
  - **实证扫参结论**：在 `D_C=512` 下，`BLOCK_H=32/64` 与 `BLOCK_N=32/64` 会因寄存器/共享内存压力拉低 Occupancy，经冷 L2 压测锁定 **`BLOCK_H=16, BLOCK_N=16, num_stages=3`** 为实测最优，冷 L2 有效带宽达 **671 GB/s**。

### 3. 原生 128×128 分块 FP8 权重重算（Triton `W8A16`）
- **动机**：`nsys` 剖析显示，在将注意力压到 `21.4 μs`（仅占整层 5%）后，**77% 的整层时间卡在了 BF16 权重 GEMV 的显存带宽墙**（~775 GB/s）。
- **设计**：DeepSeek-V3.2 原生权重即 `128×128` 分块 `float8_e4m3fn`。我们直接保留 FP8 权重在显存中，手写对齐 `BLOCK_K=128` 的 Triton `W8A16` GEMV（`M=1`）与 Tensor Core GEMM（`M>1`），每个 `128` 块仅加载 1 个标量 `scale_inv` 在寄存器内即时反量化乘加——权重带宽与显存直接减半，大矩阵实测冲到 **`905.1 GB/s`（96.7% 硬件实测上限）**，且几乎零精度损失。

### 4. 分桶 CUDA Graph 与 Packed MoE EP
- **分桶 CUDA Graph**：在实测中 `torch.compile(mode="reduce-overhead")` 因原地更新分页 KV Cache 触发 `skipping cudagraphs due to mutated inputs` 被迫回退；我们采用静态工作区 + 手动分桶 CUDA Graph，将 `nsys` 中的 `55,050` 次 `cudaLaunchKernel` 压缩为 `96` 次 `cudaGraphLaunch`。
- **Packed MoE EP**：针对双卡专家并行，采用“精确负载计数元数据交换 + 无 Padding 变长 `all_to_all_single` + Triton Grouped SwiGLU GEMM”，支持 `dense / padded_ep / packed_ep_loop / packed_ep_grouped` 四模式同权重消融。

---

## 核心实测数据摘要（RTX 4090 D）

> 完整原始数据表见 [benchmarks/ABLATION_RESULTS.md](benchmarks/ABLATION_RESULTS.md)。

### 1. 真实 DeepSeek-V3.2 3 层 DSA 逐步消融（`B=1, L=16384, H=128, K=2048`）

| 阶段 | 配置 | 单层延迟 | 吞吐 (tok/s/层) | 相对基线 | `\|Δ log-loss\|` | KL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **S1** | Expanded + Masked（展开 KV + 掩码基线） | 10.180 ms | 98.2 | 1.00× | 0.00000 | 0.00000 |
| **S2** | + 三流潜缓存 + 矩阵吸收（`einsum`，无共享） | 1.010 ms | 990.0 | 10.08× | 0.00000 | 0.00000 |
| **S3** | + 跨层 IndexShare（`NoSplit S=1`） | 0.741 ms | 1,350.2 | 13.75× | 0.00000 | 0.00000 |
| **S5** | + 动态 Split-K + 预打包 `bmm` + 融合 `qkv_a` | 0.708 ms | 1,412.6 | 14.38× | 0.00001 | 0.00000 |
| **S7** | + 分桶 CUDA Graph（BF16 最优版） | 0.519 ms | 1,928.2 | 19.61× | 0.00001 | 0.00000 |
| **S8** | + 原生 128×128 分块 FP8 权重重算（Triton W8A16） | 0.385 ms | 2,597.6 | 26.44× | 0.00004 | 0.00000 |
| **S9** | + CUDA C++ `fast_topk` + `fused_rmsnorm` | 0.350 ms | 2,855.3 | 29.09× | 0.00003 | 0.00000 |
| **S10** | + CUDA `vec16` FP8 GEMV + 零拷贝 `fused_rope` + FP8 `kv_b` 吸收 | **0.258 ms** | **3,875.4** | **39.46×** | **0.00004** | **0.00001** |
| **S11** | **全链路 E2E：`Add+RMSNorm`/`SwiGLU` + FP8 KV (-44.9%) + `1×128` FP8 `lm_head` + MTP `Q=4`** | **3.32 ms (3L)** | **301 → 1,146 (MTP)** | — | **0.00022** | **0.00011** |

### 2. 对比 PyTorch 2.8 原生强基线（`B=1, L=16384`）

| 对比维度 | PyTorch HF+SDPA | `torch.compile(RO)` | `nano-dsa` 最优版 | **加速比** |
| :--- | ---: | ---: | ---: | ---: |
| 单算子 Decode（`H=16, 64K`） | 0.8368 ms | 0.2002 ms | **0.0133 ms** | **15.06×** vs compile / **62.95×** vs SDPA |
| 单算子 Decode（`H=128, 64K`） | 6.5745 ms | 0.2123 ms | **0.0281 ms** | **7.56×** vs compile / **234.17×** vs SDPA |
| `fast_topk`（`1×16K, K=2048`） | 76.47 μs | — | **19.05 μs (CUDA)** | **4.02×** |
| `fused_rmsnorm`（`64×7168`） | 24.92 μs | — | **4.20 μs (CUDA)** | **5.94×** |
| `fused_rope`（`1×128×64`） | 14.13 μs | — | **4.12 μs (CUDA)** | **3.43×** |
| `fp8_absorb_o`（`W_uv` 矩阵吸收） | 13.27 μs (cuBLAS) | — | **4.28 μs (CUDA FP8)** | **3.10×** |
| 真实 V3.2 `ffn_gate` GEMV | 294.5 μs (cuBLAS) | — | **136.9 μs (965.4 GB/s)** | **2.15×**（**95.8% 理论峰值**） |
| 真实 V3.2 3 层 DSA（`16K`） | 2.183 ms/L | 2.086 ms/L | **0.258 ms/L (S10)** | **8.09×** vs compile / **8.46×** vs SDPA |

---

## 目录结构

```text
nano-dsa/
├── nano_dsa/
│   ├── config.py              # DeepSeek-V2-Lite / V3.2 配置与 IndexShare 调度 (93 行)
│   ├── kv_cache.py            # 前缀哈希分页 BlockManager + 三流分页潜缓存池 (152 行)
│   ├── kernels/
│   │   ├── csrc/dsa_ops.cu    # CUDA C++ 8 核：fast_topk / rmsnorm / add_rmsnorm / swiglu / rope / multi-row fp8_gemv / absorb
│   │   ├── cuda_ops.py        # CUDA C++ JIT 加载与自动回退封装
│   │   ├── dsa_decode.py      # Triton 三流 KV（含 FP8）/ 分页 Prefill & Decode Indexer / Top-K 动态 Split-K
│   │   ├── fp8_linear.py      # M=1..8 CUDA FP8 GEMV + M>8 Triton 分块 FP8 GEMM（支持 128×128 & 1×128）
│   │   └── grouped_moe.py     # Triton Grouped SwiGLU MoE GEMM
│   ├── model.py               # RMSNorm / RoPE / Chunked Flash-DSA Prefill / Matrix Absorption / Fused DenseMLP
│   ├── moe_ep.py              # Dense / Padded EP / Packed EP (loop & grouped)
│   ├── weights.py             # DeepSeek-V3.2 分片加载器（支持原生 FP8 & Per-Row FP8 lm_head 量化）
│   └── engine.py              # Continuous Batching / Prefix-Cache Skip / GPU-Sampling CUDA Graph / MTP Speculative Decode
├── tests/test_all.py          # 9 项全覆盖精度与端到端单测
└── benchmarks/
    ├── bench_v32.py           # 统一单卡基准入口（ablation / fp8 / cuda / e2e_opt / pytorch / bandwidth / e2e）
    ├── bench_moe_ep.py        # 单卡 / 双卡 MoE EP 基准（torchrun）
    └── ABLATION_RESULTS.md    # RTX 4090 D 完整消融实验留档
```

---

## 从零完整复现步骤

### 1. 环境准备（推荐 Linux + NVIDIA Ada / Hopper GPU，如 RTX 4090 / 4090 D）
- Python `>= 3.10`、PyTorch `>= 2.3`（CUDA 12.x）、Triton `>= 3.0`、`safetensors`、`pytest`

```bash
git clone https://github.com/jeremylyn0001-sudo/nano-dsa.git
cd nano-dsa
pip install -e ".[gpu,dev]" safetensors
```

### 2. 运行全套精度与端到端单元测试（无需下载外部权重）
```bash
pytest -v tests/test_all.py
```
预期输出：**9 passed**（覆盖 KV 压缩率、前缀复用与跳过重算、矩阵吸收等价、Triton Split-K 对齐、MoE EP 等价、FP8 W8A16/Per-Row 对齐、8 个 CUDA C++ 算子精度、FP8 E4M3 KV Cache 精度与内存、Continuous Batching + GPU 采样 CUDA Graph + MTP 无损投机解码）。

### 3. 按需下载 1 个真实 `DeepSeek-V3.2` 官方权重分片（仅需 4.9 GB，无需下 685 GB 全量）
`model-00001-of-000163.safetensors` 单文件即完整包含 `embed_tokens` 与前 3 层真实 V3.2 DSA（`Layer 0~2`）：

```bash
mkdir -p ./deepseek-v32-partial
BASE="https://modelscope.cn/models/deepseek-ai/DeepSeek-V3.2/resolve/master"
# 海外环境可改用: BASE="https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main"

for f in config.json model.safetensors.index.json model-00001-of-000163.safetensors; do
  curl -L -C - -A "Mozilla/5.0" "$BASE/$f" -o "./deepseek-v32-partial/$f"
done
```

### 4. 一键复现全部消融、带宽、PyTorch 对照与 E2E 实验
```bash
CKPT=./deepseek-v32-partial

# (1) 真实 DeepSeek-V3.2 逐步消融 + |Δ log-loss| & KL < 1e-2 精度验收
python benchmarks/bench_v32.py --suite ablation --ckpt-dir "$CKPT" --long-ctx 16384

# (2) 原生 FP8 W8A16 权重重算 (905 GB/s) vs cuBLAS BF16 + 真实 3 层 V3.2 对照
python benchmarks/bench_v32.py --suite fp8 --ckpt-dir "$CKPT" --long-ctx 16384

# (3) CUDA C++ 算子对照 & S10 Speed-of-Light
python benchmarks/bench_v32.py --suite cuda --ckpt-dir "$CKPT" --long-ctx 16384

# (4) 全链路 E2E 优化（Multi-Row FP8 GEMV / Add+RMSNorm / SwiGLU / FP8 KV / FP8 lm_head / MTP / Flash-DSA Prefill）
python benchmarks/bench_v32.py --suite e2e_opt --ckpt-dir "$CKPT" --long-ctx 16384

# (4) 对比 PyTorch 2.8 SDPA & torch.compile(mode="reduce-overhead")
python benchmarks/bench_v32.py --suite pytorch

# (4) 160MB L2 Flush 冷启动真实 HBM 显存带宽饱和曲线
python benchmarks/bench_v32.py --suite bandwidth

# (5) 12 层全引擎 Continuous Batching E2E (TTFT / TPOT / tok/s)
python benchmarks/bench_v32.py --suite e2e

# (6) MoE Expert Parallelism 对照（双卡请改 --nproc_per_node=2）
torchrun --nproc_per_node=1 benchmarks/bench_moe_ep.py --tokens 2048
```

### 5. （可选）使用 Nsight Systems (`nsys`) 采集微秒级时间线
```bash
nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=node \
    -o v32_fp8_timeline -f true \
    python benchmarks/bench_v32.py --suite fp8 --ckpt-dir "$CKPT" --long-ctx 16384

nsys stats --report cuda_gpu_kern_sum v32_fp8_timeline.nsys-rep | head -n 25
```
