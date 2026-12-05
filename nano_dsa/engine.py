"""Minimal nano-vllm style inference engine: Continuous Batching + Bucketed CUDA Graph."""

from collections import deque
from dataclasses import dataclass, field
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
            if n_tok + len(s.token_ids) > self.cfg.max_num_batched_tokens or not self.bm.can_allocate(len(s.token_ids)):
                break
            self.waiting.popleft()
            s.block_table, s.num_cached = self.bm.allocate_seq(s.token_ids)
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
                self.bm.free_seq(victim.block_table)
                self.waiting.appendleft(victim)
                if victim is s:
                    s = None
                    break
            if s is not None:
                decode.append(s)
        self.running = decode + self.running
        return decode, False


class BucketedCUDAGraphRunner:
    """Captures & replays decode CUDA Graphs for bucketed (batch_size, seq_bucket, attn_mode)."""

    def __init__(self, model: DeepSeekDSAModel, kv_cache: ThreeStreamKVCache, cfg: EngineConfig):
        self.model, self.kv_cache = model, kv_cache
        self.buckets = sorted(b for b in cfg.graph_buckets if b <= cfg.max_batch_size)
        self.max_blocks = (model.cfg.max_position_embeddings + cfg.block_size - 1) // cfg.block_size
        self.graphs: dict[tuple[int, int, AttnMode], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]] = {}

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
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            buf["logits"] = self.model(buf["input_ids"], ctx)
        self.graphs[(bsz, seq_bucket, attn_mode)] = (g, buf)

    @torch.inference_mode()
    def run(self, inp, pos, slots, bt, seq_lens, max_seq_len: int, attn_mode: AttnMode) -> torch.Tensor | None:
        bsz = inp.shape[0]
        bucket = next((b for b in self.buckets if bsz <= b), None)
        if bucket is None:
            return None
        key = (bucket, 1 << max(6, (max_seq_len - 1).bit_length()), attn_mode)
        if key not in self.graphs:
            self._capture(*key, inp.device)
        g, buf = self.graphs[key]
        buf["input_ids"][:bsz].copy_(inp)
        buf["positions"][:bsz].copy_(pos)
        buf["slot_mapping"][:bsz].copy_(slots)
        buf["slot_mapping"][bsz:].fill_(-1)
        buf["block_table"][:bsz, : bt.shape[1]].copy_(bt)
        buf["seq_lens"][:bsz].copy_(seq_lens)
        buf["seq_lens"][bsz:].fill_(1)
        g.replay()
        return buf["logits"][:bsz]


class NanoDSAEngine:
    def __init__(self, model_cfg: ModelConfig, engine_cfg: EngineConfig | None = None, device: str | torch.device = "cpu", attn_mode: AttnMode = AttnMode.ABSORBED_SPLITK):
        self.model_cfg = model_cfg
        self.engine_cfg = engine_cfg or EngineConfig()
        self.device = torch.device(device)
        self.dtype = getattr(torch, self.engine_cfg.dtype)
        self.attn_mode = attn_mode

        self.bm = BlockManager(self.engine_cfg.num_blocks, self.engine_cfg.block_size)
        self.kv_cache = ThreeStreamKVCache(model_cfg, self.engine_cfg.num_blocks, self.engine_cfg.block_size, self.device, self.dtype, self.engine_cfg.allocate_all_index_k)
        self.model = DeepSeekDSAModel(model_cfg).to(device=self.device, dtype=self.dtype).eval()
        self.scheduler = Scheduler(self.engine_cfg, self.bm)
        self.graph_runner = BucketedCUDAGraphRunner(self.model, self.kv_cache, self.engine_cfg) if (self.engine_cfg.use_cuda_graph and self.device.type == "cuda") else None
        self._next_id = 0

    def add_request(self, prompt_ids: list[int], sampling: SamplingParams | None = None) -> Sequence:
        seq = Sequence(self._next_id, list(prompt_ids), sampling or SamplingParams())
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
        bt = self._pad_bt(seqs)
        seq_lens = torch.tensor([len(s.token_ids) for s in seqs], dtype=torch.int32, device=self.device)
        max_l = max(len(s.token_ids) for s in seqs)

        if is_prefill:
            inp, pos, slots, cu = [], [], [], [0]
            for s in seqs:
                inp.extend(s.token_ids)
                pos.extend(range(len(s.token_ids)))
                slots.extend(s.block_table[p // bs] * bs + p % bs for p in range(len(s.token_ids)))
                cu.append(len(inp))
            ctx = ForwardContext(True, torch.tensor(pos, dtype=torch.long, device=self.device), torch.tensor(slots, dtype=torch.int32, device=self.device), bt, seq_lens, max_l, self.kv_cache, cu, self.attn_mode)
            logits = self.model(torch.tensor(inp, dtype=torch.long, device=self.device), ctx)[torch.tensor([c - 1 for c in cu[1:]], device=self.device)]
        else:
            inp = torch.tensor([s.token_ids[-1] for s in seqs], dtype=torch.long, device=self.device)
            pos = torch.tensor([len(s.token_ids) - 1 for s in seqs], dtype=torch.long, device=self.device)
            slots = torch.tensor([self.bm.append_slot(s.block_table, s.token_ids) for s in seqs], dtype=torch.int32, device=self.device)
            logits = self.graph_runner.run(inp, pos, slots, bt, seq_lens, max_l, self.attn_mode) if self.graph_runner else None
            if logits is None:
                logits = self.model(inp, ForwardContext(False, pos, slots, bt, seq_lens, max_l, self.kv_cache, attn_mode=self.attn_mode))

        finished = []
        for i, s in enumerate(seqs):
            tok = int(logits[i].argmax().item()) if s.sampling.temperature <= 0 else int(torch.multinomial(torch.softmax(logits[i].float() / s.sampling.temperature, -1), 1).item())
            s.token_ids.append(tok)
            if s.is_finished:
                self.scheduler.running.remove(s)
                self.bm.free_seq(s.block_table)
                finished.append(s)
        return finished

    def generate(self, prompts: list[list[int]], sampling: SamplingParams | None = None) -> list[list[int]]:
        seqs = [self.add_request(p, sampling) for p in prompts]
        while self.scheduler.has_unfinished():
            self.step()
        return [s.token_ids for s in seqs]
