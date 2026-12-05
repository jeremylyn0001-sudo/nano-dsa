"""Comprehensive unit tests covering every component & numerical equivalence.

Run with: pytest -v tests/test_all.py  (works on both CPU and CUDA+Triton)
"""

import torch
import pytest

from nano_dsa import (
    BlockManager,
    EngineConfig,
    ModelConfig,
    MoEEPMode,
    NanoDSAEngine,
    PackedMoEExpertParallel,
    SamplingParams,
    ThreeStreamKVCache,
)
from nano_dsa.kernels.cuda_ops import fast_topk, fp8_absorb_o, fp8_absorb_q, fused_rmsnorm, fused_rope, has_cuda_ops
from nano_dsa.kernels.dsa_decode import HAS_TRITON, dsa_sparse_decode
from nano_dsa.kernels.fp8_linear import FP8BlockLinear
from nano_dsa.model import AttnMode, ForwardContext, MLADSA, RotaryEmbedding
from nano_dsa.weights import dequant_fp8_block


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_kv_cache_compression_ratio_and_index_share():
    cfg = ModelConfig()
    expanded, absorbed, reduction = cfg.kv_bytes_per_token_per_layer(elem_bytes=2)
    assert expanded == 10240
    assert absorbed == 1152
    assert abs(reduction - 0.8875) < 1e-4

    # 78-layer F,S,S,S schedule -> 21 producer layers -> 73.08% indexer savings
    cfg78 = ModelConfig(num_layers=78, index_share_interval=4, index_share_keep_first=2)
    saved_ratio = 1.0 - len(cfg78.indexer_producer_layers()) / cfg78.num_layers
    assert abs(saved_ratio - 57 / 78) < 1e-4


def test_block_manager_prefix_reuse_and_free():
    bm = BlockManager(num_blocks=8, block_size=4)
    t1, c1 = bm.allocate_seq([1, 2, 3, 4, 5, 6])
    t2, c2 = bm.allocate_seq([1, 2, 3, 4, 9, 10])
    assert c1 == 0 and c2 == 4
    assert t1[0] == t2[0] and t1[1] != t2[1]
    bm.free_seq(t1)
    assert bm.blocks[t2[0]].ref_count == 1
    bm.free_seq(t2)
    assert bm.num_free == 8


def test_matrix_absorption_exact_equivalence():
    """Verify Absorbed MLA + Three-Stream Paged Decode matches Expanded Masked MLA."""
    torch.manual_seed(0)
    dev = _device()
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    cfg = ModelConfig.tiny()
    layer = MLADSA(cfg, layer_idx=0).to(dev, dtype).eval()
    rope_mla = RotaryEmbedding(cfg.qk_rope_head_dim, 256).to(dev)
    rope_idx = RotaryEmbedding(cfg.index_head_dim, 256).to(dev)

    bs = 8
    kv = ThreeStreamKVCache(cfg, num_blocks=16, block_size=bs, device=dev, dtype=dtype, allocate_all_index_k=True)
    seq_len = 20
    x_pre = torch.randn(seq_len, cfg.hidden_size, device=dev, dtype=dtype)
    bt = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=dev)
    ctx_pre = ForwardContext(
        is_prefill=True,
        positions=torch.arange(seq_len, device=dev),
        slot_mapping=torch.arange(seq_len, dtype=torch.int32, device=dev),
        block_table=bt,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=dev),
        max_seq_len=seq_len,
        kv_cache=kv,
        cu_seqlens=[0, seq_len],
    )
    with torch.no_grad():
        layer(x_pre, ctx_pre, rope_mla, rope_idx)

        x_dec = torch.randn(1, cfg.hidden_size, device=dev, dtype=dtype)
        base_kwargs = dict(
            is_prefill=False,
            positions=torch.tensor([seq_len], device=dev),
            slot_mapping=torch.tensor([seq_len], dtype=torch.int32, device=dev),
            block_table=bt,
            seq_lens=torch.tensor([seq_len + 1], dtype=torch.int32, device=dev),
            max_seq_len=seq_len + 1,
            kv_cache=kv,
        )
        y_exp = layer(x_dec, ForwardContext(**base_kwargs, attn_mode=AttnMode.EXPANDED_MASKED), rope_mla, rope_idx)
        y_abs = layer(x_dec, ForwardContext(**base_kwargs, attn_mode=AttnMode.ABSORBED_SPLITK), rope_mla, rope_idx)
        y_nosplit = layer(x_dec, ForwardContext(**base_kwargs, attn_mode=AttnMode.ABSORBED_NOSPLIT), rope_mla, rope_idx)

    tol = 2e-2 if dtype == torch.float16 else 1e-4
    assert (y_exp - y_abs).abs().max().item() < tol
    assert (y_abs - y_nosplit).abs().max().item() < tol


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_triton_splitk_matches_pytorch_ref():
    torch.manual_seed(1)
    dev, dtype = torch.device("cuda"), torch.float16
    bsz, h, d_c, d_r, page_size, seq_len, k_topk = 2, 16, 512, 64, 16, 4096, 2048
    n_blk = (seq_len // page_size) * bsz + 4
    kv_lat = torch.randn(n_blk, page_size, d_c, device=dev, dtype=dtype) * 0.1
    k_rope = torch.randn(n_blk, page_size, d_r, device=dev, dtype=dtype) * 0.1
    q_nope = torch.randn(bsz, h, d_c, device=dev, dtype=dtype) * 0.1
    q_rope = torch.randn(bsz, h, d_r, device=dev, dtype=dtype) * 0.1
    bt = torch.arange(bsz * (seq_len // page_size), device=dev, dtype=torch.int32).view(bsz, -1)
    seq_lens = torch.tensor([seq_len, seq_len - 100], device=dev, dtype=torch.int32)
    topk = torch.randint(0, seq_len - 100, (bsz, k_topk), device=dev, dtype=torch.int32)
    scale = (128 + 64) ** -0.5

    ref = dsa_sparse_decode(q_nope, q_rope, kv_lat, k_rope, bt, topk, seq_lens, scale, use_triton=False)
    out_nosplit = dsa_sparse_decode(q_nope, q_rope, kv_lat, k_rope, bt, topk, seq_lens, scale, num_splits=1)
    out_splitk = dsa_sparse_decode(q_nope, q_rope, kv_lat, k_rope, bt, topk, seq_lens, scale, num_splits=None)

    assert (ref - out_nosplit).abs().max().item() < 1e-2
    assert (ref - out_splitk).abs().max().item() < 1e-2


def test_moe_ep_modes_numerical_equivalence():
    """Verify Dense == Padded EP == Packed EP (loop) == Packed EP (grouped)."""
    torch.manual_seed(2)
    dev = _device()
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    cfg = ModelConfig.tiny()
    x = torch.randn(32, cfg.hidden_size, device=dev, dtype=dtype)

    dense = PackedMoEExpertParallel(cfg, mode=MoEEPMode.DENSE).to(dev, dtype).eval()
    with torch.no_grad():
        y_dense = dense(x)
        for mode in (MoEEPMode.PADDED_EP, MoEEPMode.PACKED_EP_LOOP, MoEEPMode.PACKED_EP_GROUPED):
            m = PackedMoEExpertParallel(cfg, mode=mode).to(dev, dtype).eval()
            m.load_from_dense(dense)
            y = m(x)
            tol = 2e-2 if dtype == torch.float16 else 1e-4
            assert (y_dense - y).abs().max().item() < tol


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_fp8_block_linear_matches_bf16():
    torch.manual_seed(4)
    dev = torch.device("cuda")
    for m, n, k in [(1, 256, 512), (8, 512, 256)]:
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.1
        wf = (torch.randn(n, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
        ws = torch.rand((n + 127) // 128, (k + 127) // 128, device=dev, dtype=torch.float32) * 0.05 + 0.01
        ref = torch.nn.functional.linear(x, dequant_fp8_block(wf, ws, dtype=torch.bfloat16))
        out = FP8BlockLinear(wf, ws)(x)
        rel = (ref.float() - out.float()).abs().max().item() / ref.float().abs().max().clamp(min=1e-6).item()
        assert rel < 1e-2


@pytest.mark.skipif(not (torch.cuda.is_available() and has_cuda_ops()), reason="Requires CUDA C++ extension")
def test_cuda_fast_topk_and_fused_rmsnorm():
    torch.manual_seed(5)
    dev = torch.device("cuda")
    # 1. Exact Top-K set equality (including -inf and tie values)
    scores = torch.randn(4, 16384, device=dev, dtype=torch.float32)
    scores[:, -500:] = float("-inf")
    scores[:, 100:120] = 3.14159  # tie cluster
    idx_cu = fast_topk(scores, 2048, use_cuda_ext=True)
    idx_pt = fast_topk(scores, 2048, use_cuda_ext=False)
    for b in range(4):
        v_cu = scores[b, idx_cu[b].long()].sort().values
        v_pt = scores[b, idx_pt[b].long()].sort().values
        assert torch.equal(v_cu, v_pt), "fast_topk values must exactly match PyTorch topk"
        assert idx_cu[b].unique().numel() == 2048, "fast_topk indices must be distinct"

    # 2. Fused RMSNorm matches PyTorch reference
    x = torch.randn(8, 7168, device=dev, dtype=torch.bfloat16)
    w = torch.randn(7168, device=dev, dtype=torch.bfloat16)
    y_cu = fused_rmsnorm(x, w, 1e-6, use_cuda_ext=True)
    y_pt = fused_rmsnorm(x, w, 1e-6, use_cuda_ext=False)
    assert (y_cu - y_pt).abs().max().item() < 1e-2

    # 3. Fused RoPE (both interleaved=True & False) matches PyTorch reference
    rope = RotaryEmbedding(64, 512).to(dev)
    pos = torch.tensor([5, 17], device=dev)
    xr = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)
    for inter in (True, False):
        r_cu = fused_rope(xr, rope.cos, rope.sin, pos, interleaved=inter, use_cuda_ext=True)
        r_pt = fused_rope(xr, rope.cos, rope.sin, pos, interleaved=inter, use_cuda_ext=False)
        rel = (r_cu.float() - r_pt.float()).abs().max().item() / r_pt.float().abs().max().item()
        assert rel < 1e-2

    # 4. Native FP8 kv_b_proj absorption (W_uk & W_uv) matches dequantized BF16 einsum
    H = 16
    kv_b_fp8 = (torch.randn(H * 256, 512, device=dev) * 0.3).to(torch.float8_e4m3fn)
    kv_b_sc = torch.rand(H * 2, 4, device=dev, dtype=torch.float32) * 0.05 + 0.01
    kv_b_bf16 = dequant_fp8_block(kv_b_fp8, kv_b_sc, dtype=torch.bfloat16).view(H, 256, 512)
    qn = torch.randn(2, H, 128, device=dev, dtype=torch.bfloat16) * 0.1
    ol = torch.randn(2, H, 512, device=dev, dtype=torch.bfloat16) * 0.1
    q_ref = torch.einsum("bhd,hdc->bhc", qn, kv_b_bf16[:, :128, :])
    q_cu = fp8_absorb_q(qn, kv_b_fp8, kv_b_sc)
    assert (q_ref.float() - q_cu.float()).abs().max().item() / q_ref.float().abs().max().item() < 1e-2
    o_ref = torch.einsum("bhc,hvc->bhv", ol, kv_b_bf16[:, 128:, :])
    o_cu = fp8_absorb_o(ol, kv_b_fp8, kv_b_sc)
    assert (o_ref.float() - o_cu.float()).abs().max().item() / o_ref.float().abs().max().item() < 1e-2


def test_engine_e2e_continuous_batching():
    torch.manual_seed(3)
    dev = _device()
    cfg = ModelConfig.tiny()
    ecfg = EngineConfig(
        block_size=8, num_blocks=64, max_batch_size=8,
        use_cuda_graph=(dev.type == "cuda"),
        dtype="float16" if dev.type == "cuda" else "float32",
    )
    engine = NanoDSAEngine(cfg, ecfg, device=dev, attn_mode=AttnMode.ABSORBED_SPLITK)
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 12, 13]]
    outputs = engine.generate(prompts, SamplingParams(max_tokens=6, temperature=0.0))
    assert len(outputs) == 2
    assert len(outputs[0]) == len(prompts[0]) + 6
    assert len(outputs[1]) == len(prompts[1]) + 6
    assert engine.bm.num_free == ecfg.num_blocks
