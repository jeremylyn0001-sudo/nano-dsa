"""Ultra-compact Multi-Tenant VTC + Peak/Off-Peak Tidal Scheduler.

References:
  - VTC (OSDI '24): weighted virtual token counter + idle Counter Lift for multi-tenant fairness
  - Sarathi-Serve (OSDI '24): bounded consecutive prefills to prevent online Decode TPOT starvation
  - DeepSeek API Tide & Mooncake (FAST '25): hysteresis Off-Peak/Peak/Overload backfill & early reject
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import time

from .config import EngineConfig
from .kv_cache import BlockManager


class Tier(str, Enum):
    INTERACTIVE = "interactive"  # High-priority SLO (e.g. Claude Code / Codex live turns)
    BATCH = "batch"              # Off-peak backfill (e.g. DeepSeek off-peak / async tasks)


class TideMode(str, Enum):
    OFF_PEAK = "off_peak"
    PEAK = "peak"
    OVERLOAD = "overload"


@dataclass
class Sequence:
    seq_id: int
    token_ids: list[int]
    sampling: object
    tenant_id: str = "default"
    tier: Tier = Tier.INTERACTIVE
    weight: float = 1.0
    block_table: list[int] = field(default_factory=list)
    num_cached: int = 0
    num_prompt: int = 0
    arrival_ts: float = field(default_factory=time.perf_counter)
    first_token_ts: float = 0.0
    token_ts: list[float] = field(default_factory=list)
    preemptions: int = 0
    recomputed_tokens: int = 0

    def __post_init__(self):
        self.num_prompt = len(self.token_ids)

    @property
    def is_finished(self) -> bool:
        if len(self.token_ids) - self.num_prompt >= self.sampling.max_tokens:
            return True
        return self.sampling.eos_token_id is not None and self.token_ids[-1] == self.sampling.eos_token_id

    @property
    def ttft_ms(self) -> float:
        return (self.first_token_ts - self.arrival_ts) * 1000.0 if self.first_token_ts else 0.0

    @property
    def tpot_ms(self) -> float:
        if len(self.token_ts) < 2:
            return 0.0
        return (self.token_ts[-1] - self.token_ts[0]) * 1000.0 / (len(self.token_ts) - 1)


class Scheduler:
    """Drop-in scheduler supporting legacy `fcfs` and multi-tenant `tidal_vtc` policies."""

    def __init__(self, cfg: EngineConfig, bm: BlockManager):
        self.cfg, self.bm = cfg, bm
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.mode: TideMode = TideMode.OFF_PEAK
        self.vtc: dict[str, float] = {}
        self._consec_prefills: int = 0
        self.preemptions: int = 0
        self.recomputed_tokens: int = 0
        self.rejected: int = 0

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _active_tenants(self) -> set[str]:
        return {s.tenant_id for s in self.waiting} | {s.tenant_id for s in self.running}

    def update_mode(self) -> TideMode:
        u = self.bm.kv_utilization
        has_int = any(s.tier == Tier.INTERACTIVE for s in self.waiting)
        if u >= self.cfg.kv_overload_watermark or len(self.waiting) >= self.cfg.max_waiting:
            self.mode = TideMode.OVERLOAD
        elif self.mode == TideMode.OFF_PEAK and (u >= self.cfg.kv_high_watermark or has_int):
            self.mode = TideMode.PEAK
        elif self.mode != TideMode.OFF_PEAK and u <= self.cfg.kv_low_watermark and not has_int:
            self.mode = TideMode.OFF_PEAK
        return self.mode

    def add(self, seq: Sequence) -> bool:
        if self.cfg.scheduling_policy == "tidal_vtc":
            self.update_mode()
            if seq.tier == Tier.BATCH and (self.mode == TideMode.OVERLOAD or len(self.waiting) >= self.cfg.max_waiting):
                self.rejected += 1
                return False
            active = self._active_tenants()
            if seq.tenant_id not in active:
                floor = min((self.vtc.get(t, 0.0) for t in active), default=0.0)
                self.vtc[seq.tenant_id] = max(self.vtc.get(seq.tenant_id, 0.0), floor)
            else:
                self.vtc.setdefault(seq.tenant_id, 0.0)
        self.waiting.append(seq)
        return True

    def charge_prefill(self, seq: Sequence, new_tokens: int) -> None:
        self.vtc[seq.tenant_id] = self.vtc.get(seq.tenant_id, 0.0) + (self.cfg.vtc_prefill_weight * max(new_tokens, 1)) / max(seq.weight, 1e-3)

    def charge_decode(self, seq: Sequence) -> None:
        self.vtc[seq.tenant_id] = self.vtc.get(seq.tenant_id, 0.0) + self.cfg.vtc_decode_weight / max(seq.weight, 1e-3)

    def abort(self, seq_id: int) -> bool:
        for q, is_run in ((self.waiting, False), (self.running, True)):
            for s in list(q):
                if s.seq_id == seq_id:
                    q.remove(s)
                    if is_run:
                        self.bm.free_seq(s.block_table, s.tenant_id)
                    return True
        return False

    def _pick_victim(self, current: Sequence) -> Sequence:
        if self.cfg.scheduling_policy == "fcfs" or not self.running:
            return self.running.pop() if self.running else current
        # Preempt BATCH before INTERACTIVE; within a tier, preempt highest VTC tenant first.
        pool = [s for s in self.running if s.tier == Tier.BATCH] or self.running
        victim = max(pool, key=lambda s: (self.vtc.get(s.tenant_id, 0.0), s.seq_id))
        self.running.remove(victim)
        return victim

    def _schedule_prefill_tidal(self) -> list[Sequence]:
        self.update_mode()
        if self.running and self._consec_prefills >= self.cfg.max_consecutive_prefills:
            return []
        prefill, n_tok = [], 0
        # Interactive first (lowest VTC), then Batch backfill only under KV headroom.
        for tier in (Tier.INTERACTIVE, Tier.BATCH):
            if tier == Tier.BATCH and self.mode != TideMode.OFF_PEAK and (self.running or prefill):
                continue
            cands = [s for s in self.waiting if s.tier == tier]
            if self.cfg.enable_lpm_scheduling:
                # Strict VTC fairness across tenants; SGLang LPM (-cached_tokens) breaks ties for cache locality.
                cands.sort(
                    key=lambda s: (
                        self.vtc.get(s.tenant_id, 0.0),
                        -self.bm.estimate_new_blocks(s.token_ids, s.tenant_id)[1],
                        s.seq_id,
                    )
                )
            else:
                cands.sort(key=lambda s: (self.vtc.get(s.tenant_id, 0.0), s.seq_id))
            cacheable = (tier == Tier.INTERACTIVE) or (not self.cfg.scan_resistant_batch)
            for s in cands:
                if len(prefill) >= self.cfg.max_batch_size or n_tok + len(s.token_ids) > self.cfg.max_num_batched_tokens:
                    break
                need, _ = self.bm.estimate_new_blocks(s.token_ids, s.tenant_id)
                if need > self.bm.num_free:
                    continue
                proj_u = (len(self.bm.used_ids) + need) / max(self.bm.num_blocks, 1)
                if tier == Tier.BATCH and proj_u > self.cfg.kv_high_watermark and (self.running or prefill):
                    continue
                self.waiting.remove(s)
                s.block_table, s.num_cached = self.bm.allocate_seq(s.token_ids, s.tenant_id, cacheable=cacheable)
                prefill.append(s)
                self.running.append(s)
                n_tok += len(s.token_ids)
        return prefill

    def schedule(self) -> tuple[list[Sequence], bool]:
        if self.cfg.scheduling_policy == "fcfs":
            prefill, n_tok = [], 0
            while self.waiting and len(prefill) < self.cfg.max_batch_size:
                s = self.waiting[0]
                if n_tok + len(s.token_ids) > self.cfg.max_num_batched_tokens or not self.bm.can_allocate(s.token_ids, s.tenant_id):
                    break
                self.waiting.popleft()
                s.block_table, s.num_cached = self.bm.allocate_seq(s.token_ids, s.tenant_id)
                prefill.append(s)
                self.running.append(s)
                n_tok += len(s.token_ids)
        else:
            prefill = self._schedule_prefill_tidal()
        if prefill:
            self._consec_prefills += 1
            return prefill, True

        self._consec_prefills = 0
        decode, reserved = [], 0
        # Serve INTERACTIVE decode before BATCH when batch size is saturated.
        if self.cfg.scheduling_policy == "tidal_vtc":
            self.running.sort(key=lambda s: (0 if s.tier == Tier.INTERACTIVE else 1, self.vtc.get(s.tenant_id, 0.0)))
        while self.running and len(decode) < self.cfg.max_batch_size:
            s = self.running.pop(0)
            needs_blk = (len(s.token_ids) - 1) % self.bm.block_size == 0
            while needs_blk and self.bm.num_free <= reserved:
                victim = self._pick_victim(s)
                victim.preemptions += 1
                victim.recomputed_tokens += len(victim.token_ids)
                self.preemptions += 1
                self.recomputed_tokens += len(victim.token_ids)
                self.bm.free_seq(victim.block_table, victim.tenant_id)
                self.waiting.appendleft(victim)
                if victim is s:
                    s = None
                    break
            if s is not None:
                if needs_blk:
                    reserved += 1
                decode.append(s)
        self.running = decode + self.running
        return decode, False

    def metrics(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "waiting": len(self.waiting),
            "running": len(self.running),
            "preemptions": self.preemptions,
            "recomputed_tokens": self.recomputed_tokens,
            "rejected": self.rejected,
            "vtc": dict(self.vtc),
        }
