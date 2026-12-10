# MaaS Full-Stack Stress Test & Concurrency Postmortem (RTX 5090)

本文记录 `nano-dsa` 在 **RTX 5090（32 GB）** 上针对 **4 副本、多租户、峰谷潮汐、流式断连与高峰宕机注入** 全链路压力测试中暴露的真实并发缺陷、修复方案、压测数据与系统级权衡分析。

复现脚本：[`benchmarks/bench_e2e_maas_stress.py`](bench_e2e_maas_stress.py)

---

## 1. 真实场景压测设计（Compressed 24h 4-Phase Trace）

- **硬件与模型**：1× NVIDIA GeForce RTX 5090（32 GB），DeepSeek-V3.2 宽度 **3 Dense + 1 MoE（`deepseek_v32_serving`, `hidden=7168, 128 heads, 64 routed experts`）**，4 个独立 KV Cache / BlockManager / Scheduler 副本共享只读权重（峰值显存 **16.8 GB**），每副本 L1 HBM 紧缩至仅容纳 ~3 条长请求以触发真实显存竞争与 L2 卸载。
- **四阶段并发流量（52 条异步请求，`L=1024`）**：
  1. **Phase 1 — 低谷错峰（Off-Peak Night）**：6 条 `BATCH` 离线作业 + 6 租户开发会话热身（80% 共享系统/仓库前缀）；
  2. **Phase 2 — 早高峰洪峰（Peak + Noisy Neighbor + Disconnects）**：重度刷屏租户 `heavy_org` 连续洪峰 + 6 个常规开发租户多轮异步交互 + 2 次流式中途客户端断连（Client Disconnect）+ 6 条一次性 `BATCH` 扫描干扰；
  3. **Phase 3 — 高峰单副本宕机（Mid-Peak Crash Injection）**：高峰中途注入 `rep_0` 异常崩溃；
  4. **Phase 4 — 回落恢复与排空（Recovery）**：交互回落，验证剩余 `BATCH` 作业排空、零请求死锁与全集群 KV 零泄漏。

---

## 2. 压测排查出的 3 个真实生产级并发 Bug 与修复

### Issue #1：同一步多序列跨块边界导致 KV 空闲块超卖崩溃（P0）
- **现象**：高并发紧 KV 池下，`AsyncNanoDSAEngine._run_loop()` 抛出 `KeyError: 'dictionary is empty'`。
- **根因**：在 [`nano_dsa/scheduler.py`](../nano_dsa/scheduler.py) 原 Decode 调度循环中，仅检查 `bm.num_free == 0` 触发抢占；当 `bm.num_free == 1` 且同一 Decode Batch 内有 ≥2 条序列同时跨 Block 边界（`(len(token_ids) - 1) % block_size == 0`）时，两条序列都会通过准入，随后 `engine.step()` 连续调用 `append_slot()`，第 2 条序列在空池上分配直接崩溃。
- **修复**：引入步内预留计数 `reserved`（`while needs_blk and self.bm.num_free <= reserved` 触发抢占，通过后 `reserved += 1`），并在 [`tests/test_scheduler_tidal.py`](../tests/test_scheduler_tidal.py) 中新增专项回归测试 `test_decode_same_step_block_boundary_never_overcommits`。

### Issue #2：异步后台调度循环异常静默退出导致客户端永久挂死（P0）
- **现象**：后台 `asyncio.Task`（`_run_loop`）因异常终止后，所有正在 `await q.get()` 等待流式 Token 的客户端协程永久阻塞在事件循环，无法释放连接与 KV。
- **修复**：在 [`nano_dsa/serving.py`](../nano_dsa/serving.py) 中捕获 `_run_loop` 异常并向全部活跃请求队列广播异常对象，强制唤醒所有挂起客户端并走 `finally` 路径清理队列与归还 KV 块。

### Issue #3：过载背压早拒被路由器误判为副本宕机引发级联雪崩（P1）
- **现象**：高峰 `OVERLOAD` 状态下，健康副本按 Mooncake 策略早拒 `BATCH` 请求时抛出普通 `RuntimeError`，被路由器计入 `consecutive_failures` 并标记 `ReplicaState.DEAD`，高压下可能将所有健康副本误杀形成级联雪崩。
- **修复**：在 [`nano_dsa/serving.py`](../nano_dsa/serving.py) 与 [`nano_dsa/router.py`](../nano_dsa/router.py) 中将 `OverloadRejectedError / CapacityExhaustedError` 与真实节点故障严格隔离——过载早拒仅触发 `spillovers` 跨副本分流，**绝不摘除健康副本**。

---

## 3. RTX 5090 全链路压测对比结果

回归测试：`pytest -v tests/` → **25 passed, 0 failed**（7.81s）。

| 核心指标 | Legacy（RR + FCFS + 仅 L1） | Full MaaS 全栈（PR #1~#5） | 实测结论 |
| :--- | :---: | :---: | :--- |
| **高峰单副本宕机下交互可用性** | 94.4%（`fail=2`） | **100.0%（`fail=0`）** | `failovers=1`，存活 3 副本无缝接管 |
| **多轮开发租户 TTFT P50 / P99 (ms)** | 2122.3 / 3063.2 | **1866.0 / 2888.9** | P50 降 **12.1%**，P99 降 **5.7%** |
| **有效前缀缓存命中率（L1 + L2 DMA）** | 3.3% | **16.9%**（`L1=219, L2=342`） | **5.1× 提升**（+13.5 pp） |
| **断连 + 宕机后全集群 KV 块泄漏** | 0 | **0** | 4 副本全部严格归零 |
| **集群吞吐 / 在线 TPOT P99** | 148.8 tok/s / 83.2 ms | 128.3 tok/s / 115.9 ms | 见第 4 节场景瓶颈剖析 |

---

## 4. 压测暴露的真实场景瓶颈与后续优化路线（Open Items）

1. **瓶颈 A：L2 GPU→CPU 同步卸载阻塞默认计算流（~13% 吞吐开销）**
   - **现象**：在单卡 RTX 5090 模拟 4 副本争抢算力时，Full Stack 多承接了故障转移请求并执行了 342 次 L2 CPU DMA 卸载/回载；当前 `CPUPrefixStore.offload()` 在默认 CUDA Stream 上做同步拷贝，引入约 13% 吞吐开销并抬高 TPOT P99。
   - **演进方案**：引入独立 **CUDA Copy Stream + 双缓冲异步卸载**（`torch.cuda.Stream` + Event 同步），将 L1→L2 卸载与主模型前向计算完全重叠隐藏。
2. **瓶颈 B：静态负载差阈值溢出（`imbalance_threshold`）在突发大户下打散部分热前缀**
   - **现象**：早高峰 `heavy_org` 洪峰叠加 `rep_0` 宕机导致触发 13 次 `spillovers`，部分命中热前缀的开发租户被溢出至冷副本。
   - **演进方案**：将路由溢出从纯排队长度阈值升级为 **缓存收益加权代价模型**（参考 Preble / SGLang Router：比较“当前副本排队等待时间”与“冷副本重算未命中前缀的 Prefill 时间”后再决定是否溢出）。
