"""Minimal nano-vllm style inference engine: Continuous Batching, Prefix-Cache Skip, GPU-Sampling CUDA Graph & Speculative Verification."""

from collections import deque
from dataclasses import dataclass, field
from typing import Callable
import torch

from .config import EngineConfig, ModelConfig
from .kv_cache import BlockManager, ThreeStreamKVCache
from .model import AttnMode, DeepSeekDSAModel, ForwardContext


@dataclass
class SamplingParams:
    max_tokens: int = 32
    temperature: float = 0.0
    eos_token_id: int | None = None


@dataclass
class Sequence:
    seq_id: int
    token_ids: list[int]
    sampling: SamplingParams
    tenant_id: str = "default"
    block_table: list[int] = field(default_factory=list)
    num_cached: int = 0
    num_prompt: int = 0

    def __post_init__(self):
        self.num_prompt = len(self.token_ids)

    @property
    def is_finished(self) -> bool:
        if len(self.token_ids) - self.num_prompt >= self.sampling.max_tokens:
            return True
        return self.sampling.eos_token_id is not None and self.token_ids[-1] == self.sampling.eos_token_id


class Scheduler:
    def __init__(self, cfg: EngineConfig, bm: BlockManager):
        self.cfg, self.bm = cfg, bm
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> tuple[list[Sequence], bool]:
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
        if prefill:
            return prefill, True

        decode = []
        while self.running and len(decode) < self.cfg.max_batch_size:
            s = self.running.pop(0)
            while (len(s.token_ids) - 1) % self.bm.block_size == 0 and self.bm.num_free == 0:
                victim = self.running.pop() if self.running else s
                self.bm.free_seq(victim.block_table, victim.tenant_id)
                self.waiting.appendleft(victim)
                if victim is s:
                    s = None
                    break
            if s is not None:
                decode.append(s)
        self.running = decode + self.running
        return decode, False


class BucketedCUDAGraphRunner:
    """Captures & replays decode CUDA Graphs with pinned host staging & in-graph GPU greedy argmax."""

    def __init__(self, model: DeepSeekDSAModel, kv_cache: ThreeStreamKVCache, cfg: EngineConfig):
        self.model, self.kv_cache = model, kv_cache
        self.buckets = sorted(b for b in cfg.graph_buckets if b <= cfg.max_batch_size)
        self.max_blocks = (model.cfg.max_position_embeddings + cfg.block_size - 1) // cfg.block_size
        self.graphs: dict[tuple[int, int, AttnMode], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]] = {}
        mb = self.buckets[-1] if self.buckets else cfg.max_batch_size
        self._h_inp = torch.empty(mb, dtype=torch.long, pin_memory=True)
        self._h_pos = torch.empty(mb, dtype=torch.long, pin_memory=True)
        self._h_slots = torch.empty(mb, dtype=torch.int32, pin_memory=True)
        self._h_slen = torch.empty(mb, dtype=torch.int32, pin_memory=True)
        self._h_bt = torch.empty((mb, self.max_blocks), dtype=torch.int32, pin_memory=True)

    @torch.inference_mode()
    def _capture(self, bsz: int, seq_bucket: int, attn_mode: AttnMode, dev: torch.device) -> None:
        buf = {
            "input_ids": torch.zeros(bsz, dtype=torch.long, device=dev),
            "positions": torch.zeros(bsz, dtype=torch.long, device=dev),
            "slot_mapping": torch.full((bsz,), -1, dtype=torch.int32, device=dev),
            "block_table": torch.zeros((bsz, self.max_blocks), dtype=torch.int32, device=dev),
            "seq_lens": torch.ones(bsz, dtype=torch.int32, device=dev),
        }
        ctx = ForwardContext(False, buf["positions"], buf["slot_mapping"], buf["block_table"], buf["seq_lens"], seq_bucket, self.kv_cache, attn_mode=attn_mode)
        for _ in range(2):
            buf["logits"] = self.model(buf["input_ids"], ctx)
            buf["next_tokens"] = buf["logits"].argmax(dim=-1)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            buf["logits"] = self.model(buf["input_ids"], ctx)
            buf["next_tokens"] = buf["logits"].argmax(dim=-1)
        self.graphs[(bsz, seq_bucket, attn_mode)] = (g, buf)

    @torch.inference_mode()
    def _replay(self, seqs: list[Sequence], slots: list[int], max_seq_len: int, attn_mode: AttnMode, dev: torch.device):
        bsz = len(seqs)
        bucket = next((b for b in self.buckets if bsz <= b), None)
        if bucket is None:
            return None
        key = (bucket, 1 << max(6, (max_seq_len - 1).bit_length()), attn_mode)
        if key not in self.graphs:
            self._capture(*key, dev)
        g, buf = self.graphs[key]
        mb = max(len(s.block_table) for s in seqs)
        for i, s in enumerate(seqs):
            self._h_inp[i] = s.token_ids[-1]
            self._h_pos[i] = len(s.token_ids) - 1
            self._h_slots[i] = slots[i]
            self._h_slen[i] = len(s.token_ids)
            bt = s.block_table
            self._h_bt[i, : len(bt)] = torch.tensor(bt, dtype=torch.int32)
        buf["input_ids"][:bsz].copy_(self._h_inp[:bsz], non_blocking=True)
        buf["positions"][:bsz].copy_(self._h_pos[:bsz], non_blocking=True)
        buf["slot_mapping"][:bsz].copy_(self._h_slots[:bsz], non_blocking=True)
        if bsz < bucket:
            buf["slot_mapping"][bsz:].fill_(-1)
            buf["seq_lens"][bsz:].fill_(1)
        buf["block_table"][:bsz, :mb].copy_(self._h_bt[:bsz, :mb], non_blocking=True)
        buf["seq_lens"][:bsz].copy_(self._h_slen[:bsz], non_blocking=True)
        g.replay()
        return buf

    def run_greedy(self, seqs: list[Sequence], slots: list[int], max_seq_len: int, attn_mode: AttnMode, dev: torch.device) -> list[int] | None:
        buf = self._replay(seqs, slots, max_seq_len, attn_mode, dev)
        return buf["next_tokens"][: len(seqs)].tolist() if buf is not None else None

    def run_logits(self, seqs: list[Sequence], slots: list[int], max_seq_len: int, attn_mode: AttnMode, dev: torch.device) -> torch.Tensor | None:
        buf = self._replay(seqs, slots, max_seq_len, attn_mode, dev)
        return buf["logits"][: len(seqs)] if buf is not None else None


class NanoDSAEngine:
    def __init__(self, model_cfg: ModelConfig, engine_cfg: EngineConfig | None = None, device: str | torch.device = "cpu", attn_mode: AttnMode = AttnMode.ABSORBED_SPLITK):
        self.model_cfg = model_cfg
        self.engine_cfg = engine_cfg or EngineConfig()
        self.device = torch.device(device)
        self.dtype = getattr(torch, self.engine_cfg.dtype)
        self.attn_mode = attn_mode

        self.bm = BlockManager(
            self.engine_cfg.num_blocks,
            self.engine_cfg.block_size,
            tenant_isolation=self.engine_cfg.tenant_isolation,
        )
        self.kv_cache = ThreeStreamKVCache(
            model_cfg, self.engine_cfg.num_blocks, self.engine_cfg.block_size,
            self.device, self.dtype, self.engine_cfg.allocate_all_index_k, kv_dtype=self.engine_cfg.kv_dtype,
        )
        self.model = DeepSeekDSAModel(model_cfg).to(device=self.device, dtype=self.dtype).eval()
        self.scheduler = Scheduler(self.engine_cfg, self.bm)
        self.graph_runner = BucketedCUDAGraphRunner(self.model, self.kv_cache, self.engine_cfg) if (self.engine_cfg.use_cuda_graph and self.device.type == "cuda") else None
        self._next_id = 0

    def add_request(
        self, prompt_ids: list[int], sampling: SamplingParams | None = None, tenant_id: str = "default"
    ) -> Sequence:
        seq = Sequence(self._next_id, list(prompt_ids), sampling or SamplingParams(), tenant_id=tenant_id)
        self._next_id += 1
        self.scheduler.add(seq)
        return seq

    def _pad_bt(self, seqs: list[Sequence]) -> torch.Tensor:
        mb = max(len(s.block_table) for s in seqs)
        bt = torch.zeros((len(seqs), mb), dtype=torch.int32, device=self.device)
        for i, s in enumerate(seqs):
            bt[i, : len(s.block_table)] = torch.tensor(s.block_table, dtype=torch.int32, device=self.device)
        return bt

    @torch.inference_mode()
    def step(self) -> list[Sequence]:
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            return []
        bs = self.bm.block_size
        max_l = max(len(s.token_ids) for s in seqs)
        next_toks: list[int] | None = None

        if is_prefill:
            bt = self._pad_bt(seqs)
            seq_lens = torch.tensor([len(s.token_ids) for s in seqs], dtype=torch.int32, device=self.device)
            inp, pos, slots, cu = [], [], [], [0]
            for s in seqs:
                skip = min(s.num_cached, len(s.token_ids) - 1)
                inp.extend(s.token_ids[skip:])
                pos.extend(range(skip, len(s.token_ids)))
                slots.extend(s.block_table[p // bs] * bs + p % bs for p in range(skip, len(s.token_ids)))
                cu.append(len(inp))
            ctx = ForwardContext(
                True, torch.tensor(pos, dtype=torch.long, device=self.device),
                torch.tensor(slots, dtype=torch.int32, device=self.device), bt, seq_lens, max_l,
                self.kv_cache, cu, self.attn_mode, prefill_chunk_size=self.engine_cfg.prefill_chunk_size,
            )
            logits = self.model(torch.tensor(inp, dtype=torch.long, device=self.device), ctx)[torch.tensor([c - 1 for c in cu[1:]], device=self.device)]
        else:
            slots_l = [self.bm.append_slot(s.block_table, s.token_ids, tenant_id=s.tenant_id) for s in seqs]
            all_greedy = all(s.sampling.temperature <= 0 for s in seqs)
            if self.graph_runner and all_greedy:
                next_toks = self.graph_runner.run_greedy(seqs, slots_l, max_l, self.attn_mode, self.device)
            elif self.graph_runner:
                logits = self.graph_runner.run_logits(seqs, slots_l, max_l, self.attn_mode, self.device)
            else:
                logits = None
            if next_toks is None and logits is None:
                bt = self._pad_bt(seqs)
                seq_lens = torch.tensor([len(s.token_ids) for s in seqs], dtype=torch.int32, device=self.device)
                inp = torch.tensor([s.token_ids[-1] for s in seqs], dtype=torch.long, device=self.device)
                pos = torch.tensor([len(s.token_ids) - 1 for s in seqs], dtype=torch.long, device=self.device)
                slots = torch.tensor(slots_l, dtype=torch.int32, device=self.device)
                logits = self.model(inp, ForwardContext(False, pos, slots, bt, seq_lens, max_l, self.kv_cache, attn_mode=self.attn_mode))

        finished = []
        for i, s in enumerate(seqs):
            if next_toks is not None:
                tok = int(next_toks[i])
            elif s.sampling.temperature <= 0:
                tok = int(logits[i].argmax().item())
            else:
                tok = int(torch.multinomial(torch.softmax(logits[i].float() / s.sampling.temperature, -1), 1).item())
            s.token_ids.append(tok)
            if s.is_finished:
                self.scheduler.running.remove(s)
                self.bm.free_seq(s.block_table, s.tenant_id)
                finished.append(s)
        return finished

    def generate(
        self,
        prompts: list[list[int]],
        sampling: SamplingParams | None = None,
        tenant_ids: list[str] | None = None,
    ) -> list[list[int]]:
        if tenant_ids is not None and len(tenant_ids) != len(prompts):
            raise ValueError("tenant_ids length must match prompts length")
        seqs = [
            self.add_request(p, sampling, tenant_id=(tenant_ids[i] if tenant_ids is not None else "default"))
            for i, p in enumerate(prompts)
        ]
        while self.scheduler.has_unfinished():
            self.step()
        return [s.token_ids for s in seqs]

    @torch.inference_mode()
    def generate_speculative(
        self,
        prompt_ids: list[int],
        draft_fn: Callable[[list[int], int], list[int]],
        max_tokens: int = 32,
        num_spec: int = 3,
        eos_token_id: int | None = None,
        tenant_id: str = "default",
    ) -> tuple[list[int], dict[str, float]]:
        """Lossless greedy MTP / Speculative Decoding using single-pass multi-token verification (M=K+1)."""
        bs = self.bm.block_size
        s = Sequence(self._next_id, list(prompt_ids), SamplingParams(max_tokens=max_tokens, eos_token_id=eos_token_id), tenant_id=tenant_id)
        self._next_id += 1
        s.block_table, s.num_cached = self.bm.allocate_seq(s.token_ids, tenant_id)

        # 1. Prefill prompt (skipping cached prefix)
        skip = min(s.num_cached, len(s.token_ids) - 1)
        pos = torch.arange(skip, len(s.token_ids), dtype=torch.long, device=self.device)
        slots = torch.tensor([s.block_table[p // bs] * bs + p % bs for p in range(skip, len(s.token_ids))], dtype=torch.int32, device=self.device)
        bt = torch.tensor([s.block_table], dtype=torch.int32, device=self.device)
        ctx = ForwardContext(True, pos, slots, bt, torch.tensor([len(s.token_ids)], dtype=torch.int32, device=self.device), len(s.token_ids), self.kv_cache, [0, len(pos)], self.attn_mode, prefill_chunk_size=self.engine_cfg.prefill_chunk_size)
        first_tok = int(self.model(torch.tensor(s.token_ids[skip:], dtype=torch.long, device=self.device), ctx)[-1].argmax().item())
        s.token_ids.append(first_tok)

        steps = accepted = drafted = 0
        while not s.is_finished:
            rem = max_tokens - (len(s.token_ids) - s.num_prompt)
            k = min(num_spec, max(rem - 1, 0))
            drafts = draft_fn(s.token_ids, k) if k > 0 else []
            k = len(drafts)
            base_len = len(s.token_ids)  # last accepted token sits at base_len - 1 (KV not written yet)
            q_toks = [s.token_ids[-1]] + drafts
            q_slots = [self.bm.append_slot(s.block_table, s.token_ids, cache_hash=False, tenant_id=tenant_id)]
            for d in drafts:
                s.token_ids.append(d)
                q_slots.append(self.bm.append_slot(s.block_table, s.token_ids, cache_hash=False, tenant_id=tenant_id))
            q_pos = torch.arange(base_len - 1, base_len + k, dtype=torch.long, device=self.device)
            bt = torch.tensor([s.block_table], dtype=torch.int32, device=self.device)
            ctx = ForwardContext(True, q_pos, torch.tensor(q_slots, dtype=torch.int32, device=self.device), bt, torch.tensor([base_len + k], dtype=torch.int32, device=self.device), base_len + k, self.kv_cache, [0, k + 1], self.attn_mode)
            preds = self.model(torch.tensor(q_toks, dtype=torch.long, device=self.device), ctx).argmax(dim=-1).tolist()

            # Roll back tentative drafts & emit verified tokens
            del s.token_ids[base_len:]
            n_acc = 0
            for j in range(k):
                if preds[j] == drafts[j]:
                    s.token_ids.append(drafts[j])
                    n_acc += 1
                    if s.is_finished:
                        break
                else:
                    s.token_ids.append(preds[j])
                    break
            else:
                if not s.is_finished:
                    s.token_ids.append(preds[k])
            self.bm.trim_seq(s.block_table, len(s.token_ids) - 1, tenant_id=tenant_id)
            steps += 1
            accepted += n_acc
            drafted += k

        out = list(s.token_ids)
        self.bm.free_seq(s.block_table, tenant_id=tenant_id)
        return out, {"steps": steps, "drafted": drafted, "accepted": accepted, "accept_rate": accepted / max(drafted, 1), "toks_per_step": (len(out) - s.num_prompt - 1) / max(steps, 1)}
