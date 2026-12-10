"""Minimal Async Streaming Engine, Load-Aware Speculative Harness & Prometheus Metrics.

References:
  - vLLM AsyncLLMEngine / SGLang Engine: non-blocking token streaming & disconnect KV reclamation
  - EAGLE-Harness / DeepSeek online MTP switch: enable speculative decode in Off-Peak low concurrency
    (memory-bound) to cut TPOT, auto-disable in Peak high concurrency (compute-bound) to protect throughput.
"""

import asyncio
from typing import AsyncIterator, Callable

from .engine import NanoDSAEngine, SamplingParams
from .router import PrefixAwareRouter
from .scheduler import Sequence, TideMode, Tier


class OverloadRejectedError(RuntimeError):
    """Raised when scheduler early-rejects a request under OVERLOAD backpressure."""


class AsyncNanoDSAEngine:
    """Async streaming wrapper over NanoDSAEngine with immediate KV reclamation on cancel/timeout."""

    def __init__(self, engine: NanoDSAEngine):
        self.engine = engine
        self._queues: dict[int, asyncio.Queue[int | Exception | None]] = {}
        self._emitted: dict[int, int] = {}
        self._loop_task: asyncio.Task | None = None
        self._wakeup = asyncio.Event()
        self.aborted_disconnects: int = 0
        self.aborted_timeouts: int = 0

    def _ensure_loop(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run_loop())

    async def _run_loop(self) -> None:
        try:
            while self._queues or self.engine.scheduler.has_unfinished():
                if not self.engine.scheduler.has_unfinished():
                    self._wakeup.clear()
                    await self._wakeup.wait()
                    continue
                finished = self.engine.step()
                # Push newly generated tokens for all active & just-finished sequences
                for s in list(self.engine.scheduler.running) + finished:
                    q = self._queues.get(s.seq_id)
                    if q is None:
                        continue
                    prev = self._emitted.get(s.seq_id, s.num_prompt)
                    for tok in s.token_ids[prev:]:
                        q.put_nowait(tok)
                    self._emitted[s.seq_id] = len(s.token_ids)
                for s in finished:
                    q = self._queues.pop(s.seq_id, None)
                    self._emitted.pop(s.seq_id, None)
                    if q is not None:
                        q.put_nowait(None)
                await asyncio.sleep(0)
        except Exception as exc:
            for q in list(self._queues.values()):
                q.put_nowait(exc)
            self._queues.clear()
            self._emitted.clear()

    async def stream_generate(
        self,
        prompt_ids: list[int],
        sampling: SamplingParams | None = None,
        tenant_id: str = "default",
        tier: Tier = Tier.INTERACTIVE,
        timeout_s: float | None = None,
    ) -> AsyncIterator[int]:
        """Yield generated token IDs as they arrive; cancel/timeout immediately frees KV blocks."""
        seq = self.engine.add_request(prompt_ids, sampling, tenant_id=tenant_id, tier=tier)
        if seq is None:
            raise OverloadRejectedError("Request rejected under overload")
        q: asyncio.Queue[int | Exception | None] = asyncio.Queue()
        self._queues[seq.seq_id] = q
        self._emitted[seq.seq_id] = seq.num_prompt
        self._ensure_loop()
        self._wakeup.set()

        done = False
        try:
            while True:
                item = await (asyncio.wait_for(q.get(), timeout=timeout_s) if timeout_s is not None else q.get())
                if item is None:
                    done = True
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        except asyncio.TimeoutError:
            self.aborted_timeouts += 1
            raise
        except (asyncio.CancelledError, GeneratorExit):
            self.aborted_disconnects += 1
            raise
        finally:
            if not done:
                self._queues.pop(seq.seq_id, None)
                self._emitted.pop(seq.seq_id, None)
                self.engine.abort_request(seq.seq_id)

    async def generate_one(
        self,
        prompt_ids: list[int],
        sampling: SamplingParams | None = None,
        tenant_id: str = "default",
        tier: Tier = Tier.INTERACTIVE,
        timeout_s: float | None = None,
    ) -> list[int]:
        out = list(prompt_ids)
        async for tok in self.stream_generate(prompt_ids, sampling, tenant_id=tenant_id, tier=tier, timeout_s=timeout_s):
            out.append(tok)
        return out


class LoadAwareSpecHarness:
    """EAGLE-Harness / DeepSeek-style load-aware speculative switch (Off-Peak MTP vs Peak Batching)."""

    def __init__(
        self,
        async_engine: AsyncNanoDSAEngine,
        draft_fn: Callable[[list[int], int], list[int]],
        num_spec: int = 3,
        spec_max_concurrency: int = 1,
    ):
        self.async_engine = async_engine
        self.engine = async_engine.engine
        self.draft_fn = draft_fn
        self.num_spec = num_spec
        self.spec_max_concurrency = spec_max_concurrency
        self.spec_calls = self.batch_calls = 0

    def should_speculate(self, active_requests: int) -> bool:
        if self.num_spec <= 0:
            return False
        return active_requests <= self.spec_max_concurrency and self.engine.scheduler.mode != TideMode.OVERLOAD

    async def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int = 16,
        tenant_id: str = "default",
        tier: Tier = Tier.INTERACTIVE,
        active_hint: int | None = None,
    ) -> tuple[list[int], str]:
        active = active_hint if active_hint is not None else (len(self.async_engine._queues) + 1)
        if self.should_speculate(active) and not self.engine.scheduler.has_unfinished():
            self.spec_calls += 1
            out, _ = self.engine.generate_speculative(
                prompt_ids, self.draft_fn, max_tokens=max_tokens, num_spec=self.num_spec, tenant_id=tenant_id
            )
            return out, "speculative"
        self.batch_calls += 1
        out = await self.async_engine.generate_one(
            prompt_ids, SamplingParams(max_tokens=max_tokens, temperature=0.0), tenant_id=tenant_id, tier=tier
        )
        return out, "continuous_batch"


def prometheus_metrics(engine: NanoDSAEngine, router: PrefixAwareRouter | None = None) -> str:
    """Render compact Prometheus /metrics exposition for MaaS observability."""
    bm, sch = engine.bm.stats(), engine.scheduler.metrics()
    lines = [
        f"nano_dsa_kv_utilization {bm['kv_utilization']:.4f}",
        f"nano_dsa_prefix_hit_rate {bm['prefix_hit_rate']:.4f}",
        f"nano_dsa_l2_hits_total {bm.get('l2_cache_hits', 0)}",
        f"nano_dsa_waiting_requests {sch['waiting']}",
        f"nano_dsa_running_requests {sch['running']}",
        f"nano_dsa_preemptions_total {sch['preemptions']}",
        f"nano_dsa_rejected_total {sch['rejected']}",
    ]
    if router is not None:
        rs = router.stats()
        lines.extend([
            f"nano_dsa_router_routed_total {rs['routed']}",
            f"nano_dsa_router_spillovers_total {rs['spillovers']}",
            f"nano_dsa_router_failovers_total {rs['failovers']}",
            f"nano_dsa_router_healthy_replicas {rs['healthy']}",
        ])
    return "\n".join(lines) + "\n"
