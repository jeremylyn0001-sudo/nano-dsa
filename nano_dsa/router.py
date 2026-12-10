"""Minimal Multi-Replica Tenant Prefix-Aware Router with Spillover & Fault Failover.

References:
  - SGLang Router / Preble (ICLR '25): tenant-scoped prefix affinity + load-imbalance spillover
  - vLLM-Omni (#10881 / #11127): replica health state machine, fault isolation & capacity-vs-dead separation
"""

from dataclasses import dataclass
from enum import Enum

from .engine import NanoDSAEngine, SamplingParams
from .scheduler import Sequence, Tier


class ReplicaState(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    DEAD = "dead"


class NoHealthyReplicaError(RuntimeError):
    """Raised when all replicas in the pool are DEAD."""


class CapacityExhaustedError(RuntimeError):
    """Raised when healthy replicas exist, but all have reached max_sessions."""


@dataclass
class Replica:
    replica_id: str
    engine: NanoDSAEngine
    max_sessions: int = 32
    state: ReplicaState = ReplicaState.HEALTHY
    active_sessions: int = 0
    consecutive_failures: int = 0

    @property
    def load(self) -> int:
        return self.active_sessions + len(self.engine.scheduler.waiting) + len(self.engine.scheduler.running)

    @property
    def kv_util(self) -> float:
        return self.engine.bm.kv_utilization


class PrefixAwareRouter:
    """Routes multi-tenant requests across replicas with prefix affinity, spillover, and failover."""

    def __init__(
        self,
        replicas: list[Replica],
        policy: str = "prefix_aware",  # "round_robin" | "least_session" | "prefix_aware"
        imbalance_threshold: int = 4,
        fail_threshold: int = 2,
        prefix_blocks: int = 2,
    ):
        self.replicas = list(replicas)
        self.policy = policy
        self.imbalance_threshold = imbalance_threshold
        self.fail_threshold = fail_threshold
        self.prefix_blocks = prefix_blocks
        self._rr_idx = 0
        self.routed = self.spillovers = self.failovers = self.affinity_hits = 0

    def _eligible(self, exclude: set[str] | None = None) -> list[Replica]:
        ex = exclude or set()
        alive = [r for r in self.replicas if r.state != ReplicaState.DEAD and r.replica_id not in ex]
        if not alive:
            raise NoHealthyReplicaError("No healthy replicas available")
        avail = [r for r in alive if r.active_sessions < r.max_sessions]
        if not avail:
            raise CapacityExhaustedError("All healthy replicas reached max_sessions")
        return avail

    def mark_dead(self, replica_id: str) -> None:
        for r in self.replicas:
            if r.replica_id == replica_id:
                r.state = ReplicaState.DEAD

    def mark_healthy(self, replica_id: str) -> None:
        for r in self.replicas:
            if r.replica_id == replica_id:
                r.state, r.consecutive_failures = ReplicaState.HEALTHY, 0

    def select_replica(
        self, prompt_ids: list[int], tenant_id: str = "default", exclude: set[str] | None = None
    ) -> Replica:
        avail = self._eligible(exclude)
        if self.policy == "round_robin":
            rep = avail[self._rr_idx % len(avail)]
            self._rr_idx += 1
            return rep

        least = min(avail, key=lambda r: (r.load, r.kv_util, r.replica_id))
        if self.policy == "least_session":
            return least

        # Prefix-Aware (SGLang Router + Preble): pick replica with longest cached prefix (or consistent hash),
        # then spill over to `least` if load imbalance exceeds threshold.
        scored = [(r.engine.bm.estimate_new_blocks(prompt_ids, tenant_id)[1], r) for r in avail]
        max_cached = max(c for c, _ in scored)
        if max_cached > 0:
            best = min((r for c, r in scored if c == max_cached), key=lambda r: (r.load, r.kv_util))
            self.affinity_hits += 1
        else:
            key = avail[0].engine.bm.prefix_key(prompt_ids, tenant_id, max_blocks=self.prefix_blocks)
            best = avail[abs(key) % len(avail)]

        if best.load - least.load >= self.imbalance_threshold:
            self.spillovers += 1
            return least
        return best

    def route_and_generate(
        self,
        prompt_ids: list[int],
        sampling: SamplingParams | None = None,
        tenant_id: str = "default",
        tier: Tier = Tier.INTERACTIVE,
    ) -> tuple[Replica, Sequence]:
        """Dispatch request with automatic fault isolation & graceful failover to surviving replicas."""
        tried: set[str] = set()
        while True:
            rep = self.select_replica(prompt_ids, tenant_id, exclude=tried)
            rep.active_sessions += 1
            try:
                seq = rep.engine.add_request(prompt_ids, sampling, tenant_id=tenant_id, tier=tier)
                if seq is None:
                    raise CapacityExhaustedError(f"Replica {rep.replica_id} rejected request under overload")
                while rep.engine.scheduler.has_unfinished():
                    rep.engine.step()
                rep.consecutive_failures = 0
                if rep.state == ReplicaState.DEGRADED:
                    rep.state = ReplicaState.HEALTHY
                self.routed += 1
                return rep, seq
            except CapacityExhaustedError:
                # Overload backpressure is NOT a replica crash: try another healthy replica without marking DEAD.
                tried.add(rep.replica_id)
                self.spillovers += 1
            except Exception:
                tried.add(rep.replica_id)
                rep.consecutive_failures += 1
                rep.state = ReplicaState.DEAD if rep.consecutive_failures >= self.fail_threshold else ReplicaState.DEGRADED
                self.failovers += 1
            finally:
                rep.active_sessions = max(0, rep.active_sessions - 1)

    def stats(self) -> dict[str, int]:
        return {
            "routed": self.routed,
            "affinity_hits": self.affinity_hits,
            "spillovers": self.spillovers,
            "failovers": self.failovers,
            "healthy": sum(r.state == ReplicaState.HEALTHY for r in self.replicas),
            "dead": sum(r.state == ReplicaState.DEAD for r in self.replicas),
        }
