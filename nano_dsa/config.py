from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """DeepSeek-V2-Lite + V3.2 DSA default configuration."""
    vocab_size: int = 32000
    hidden_size: int = 2048
    num_layers: int = 27
    num_heads: int = 16
    # MLA low-rank dimensions: expanded KV = (128+64+128)*16*2 = 10,240B, latent = (512+64)*2 = 1,152B (-88.8%)
    q_lora_rank: int = 768
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    # DSA Lightning Indexer & IndexShare
    index_n_heads: int = 16
    index_head_dim: int = 128
    index_topk: int = 2048
    index_share_interval: int = 4       # F, S, S, S cross-layer sharing
    index_share_keep_first: int = 2     # keep layer 0..1 full; e.g. 27L->8F (70.4%), 78L->21F (73.1%)
    # MoE / Dense hybrid (DeepSeek-V3.2 uses dense FFN for first_k_dense_replace=3 layers)
    first_k_dense_replace: int = 0
    intermediate_size: int = 0
    num_routed_experts: int = 64
    num_shared_experts: int = 2
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 1408
    # Misc
    max_position_embeddings: int = 65536
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def indexer_producer_layers(self) -> list[int]:
        """Return layer indices that run Lightning Indexer; others reuse previous producer's top-k."""
        if self.index_share_interval <= 1:
            return list(range(self.num_layers))
        keep = min(self.index_share_keep_first, self.num_layers)
        producers = list(range(keep))
        start = max(keep - 1, 0) + self.index_share_interval
        producers.extend(range(start, self.num_layers, self.index_share_interval))
        return producers

    def indexer_layer_map(self) -> dict[int, int]:
        """Map producer layer_idx -> compact index_k pool slot (shared layers omitted)."""
        return {layer_id: slot for slot, layer_id in enumerate(self.indexer_producer_layers())}

    def kv_bytes_per_token_per_layer(self, elem_bytes: int = 2) -> tuple[int, int, float]:
        """Return (expanded_kv_bytes, absorbed_primary_kv_bytes, reduction_ratio)."""
        expanded = (self.qk_head_dim + self.v_head_dim) * self.num_heads * elem_bytes
        absorbed = (self.kv_lora_rank + self.qk_rope_head_dim) * elem_bytes
        return expanded, absorbed, 1.0 - absorbed / expanded

    @classmethod
    def deepseek_v32(cls, num_layers: int = 4) -> "ModelConfig":
        """Exact official DeepSeek-V3.2 (671B) architecture sliced to `num_layers` real DSA layers."""
        return cls(
            vocab_size=129280, hidden_size=7168, num_layers=num_layers, num_heads=128,
            q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
            index_n_heads=64, index_head_dim=128, index_topk=2048,
            index_share_interval=4, index_share_keep_first=1,
            first_k_dense_replace=3, intermediate_size=18432,
            num_routed_experts=256, num_shared_experts=1, num_experts_per_tok=8, moe_intermediate_size=2048,
            max_position_embeddings=65536, rope_theta=10000.0,
        )

    @classmethod
    def deepseek_v32_serving(cls, num_layers: int = 4) -> "ModelConfig":
        """3 Dense + 1 MoE V3.2-width preset (~13.2 GB BF16) sized for single-GPU 32GB multi-tenant serving."""
        cfg = cls.deepseek_v32(num_layers=num_layers)
        cfg.num_routed_experts = 64
        return cfg

    @classmethod
    def tiny(cls) -> "ModelConfig":
        """Compact preset for fast CPU unit tests."""
        return cls(
            vocab_size=256, hidden_size=128, num_layers=8, num_heads=8,
            q_lora_rank=64, kv_lora_rank=64, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16,
            index_n_heads=4, index_head_dim=32, index_topk=16, index_share_interval=4, index_share_keep_first=1,
            num_routed_experts=8, num_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=64,
            max_position_embeddings=1024,
        )


@dataclass
class EngineConfig:
    block_size: int = 16
    num_blocks: int = 1024
    max_batch_size: int = 64
    max_num_batched_tokens: int = 4096
    use_cuda_graph: bool = True
    graph_buckets: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])
    dtype: str = "float16"
    kv_dtype: str = "auto"              # "auto" (model dtype) or "fp8" (E4M3 kv_latent & index_k)
    prefill_chunk_size: int = 512
    allocate_all_index_k: bool = False
    tenant_isolation: bool = True       # Isolate Prefix Cache per tenant_id (Claude Code / Codex style)
    # Multi-tenant VTC + Peak/Off-Peak Tidal scheduling (OSDI '24 VTC & Sarathi-Serve / DeepSeek Tide)
    scheduling_policy: str = "tidal_vtc"  # "fcfs" or "tidal_vtc"
    kv_low_watermark: float = 0.70
    kv_high_watermark: float = 0.85
    kv_overload_watermark: float = 0.95
    max_waiting: int = 256
    max_consecutive_prefills: int = 1
    vtc_prefill_weight: float = 1.0
    vtc_decode_weight: float = 2.0
    # Hierarchical Prefix Cache (L1 HBM + L2 Pinned CPU RAM, Scan-Resistant SLRU & SGLang LPM)
    l2_cpu_blocks: int = 0              # >0 enables L1->L2 CPU DRAM offload (Mooncake / HiCache)
    enable_lpm_scheduling: bool = True  # SGLang-style Longest-Prefix-Match tie-breaking
    scan_resistant_batch: bool = True   # Prevent one-shot BATCH traffic from evicting hot INTERACTIVE prefixes
