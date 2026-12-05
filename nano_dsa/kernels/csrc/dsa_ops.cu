#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_to_ordered(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

template <typename T>
__device__ __forceinline__ float to_float(T v);
template <> __device__ __forceinline__ float to_float<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <> __device__ __forceinline__ __half from_float<__half>(float v) { return __float2half(v); }

// Fast Ada/Hopper hardware e4m3x2 -> half2 -> 2x float conversion
__device__ __forceinline__ void cvt_fp8x2_to_float2(uint16_t raw2, float& f0, float& f1) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    __half2 hh = *reinterpret_cast<__half2*>(&h2);
    float2 ff = __half22float2(hh);
    f0 = ff.x;
    f1 = ff.y;
}

__device__ __forceinline__ float cvt_fp8_to_float(uint8_t raw) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&h));
}

// ---------------------------------------------------------------------------
// 1. fast_topk: Single-block 8-bit 4-pass Radix-Histogram exact Top-K
// ---------------------------------------------------------------------------
__global__ void fast_topk_kernel(const float* __restrict__ scores, int32_t* __restrict__ out_indices, int L, int K) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = scores + static_cast<size_t>(b) * L;
    int32_t* out = out_indices + static_cast<size_t>(b) * K;

    __shared__ uint32_t hist_rep[8][256];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_rem_k, s_gt_pos, s_eq_pos;

    if (tid == 0) { s_prefix = 0; s_mask = 0; s_rem_k = K; s_gt_pos = 0; s_eq_pos = 0; }
    __syncthreads();

    const int lane_rep = tid & 7;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int L4 = aligned4 ? (L >> 2) : 0;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = tid; i < 8 * 256; i += blockDim.x) hist_rep[i >> 8][i & 255] = 0;
        __syncthreads();

        for (int i = tid; i < L4; i += blockDim.x) {
            float4 v = row4[i];
            uint32_t ks[4] = { float_to_ordered(v.x), float_to_ordered(v.y), float_to_ordered(v.z), float_to_ordered(v.w) };
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if ((ks[j] & mask) == prefix) atomicAdd(&hist_rep[lane_rep][(ks[j] >> shift) & 0xFFu], 1u);
        }
        for (int i = (L4 << 2) + tid; i < L; i += blockDim.x) {
            uint32_t k = float_to_ordered(row[i]);
            if ((k & mask) == prefix) atomicAdd(&hist_rep[lane_rep][(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        if (tid < 256) {
            uint32_t sum = 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) sum += hist_rep[r][tid];
            hist[tid] = sum;
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem_k;
            uint32_t above = 0, chosen = 0;
            for (int bkt = 255; bkt >= 0; --bkt) {
                uint32_t c = hist[bkt];
                if (static_cast<int>(above + c) >= rem) { chosen = static_cast<uint32_t>(bkt); break; }
                above += c;
            }
            s_rem_k = rem - static_cast<int>(above);
            s_prefix = prefix | (chosen << shift);
            s_mask = mask | (0xFFu << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem_k, num_gt = K - rem_eq;
    for (int i = tid; i < L4; i += blockDim.x) {
        float4 v = row4[i];
        int base = i << 2;
        uint32_t ks[4] = { float_to_ordered(v.x), float_to_ordered(v.y), float_to_ordered(v.z), float_to_ordered(v.w) };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ks[j] > thresh) { int p = atomicAdd(&s_gt_pos, 1); if (p < num_gt) out[p] = base + j; }
            else if (ks[j] == thresh) { int p = atomicAdd(&s_eq_pos, 1); if (p < rem_eq) out[num_gt + p] = base + j; }
        }
    }
    for (int i = (L4 << 2) + tid; i < L; i += blockDim.x) {
        uint32_t k = float_to_ordered(row[i]);
        if (k > thresh) { int p = atomicAdd(&s_gt_pos, 1); if (p < num_gt) out[p] = i; }
        else if (k == thresh) { int p = atomicAdd(&s_eq_pos, 1); if (p < rem_eq) out[num_gt + p] = i; }
    }
}

// ---------------------------------------------------------------------------
// 2. fused_rmsnorm: 128-bit (uint4 = 8 x bf16/fp16) single-pass register-cached RMSNorm
// ---------------------------------------------------------------------------
template <typename T>
__global__ void fused_rmsnorm_vec8_kernel(const T* __restrict__ x, const T* __restrict__ w, T* __restrict__ y, int D, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x, D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * D);
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    uint4* y8 = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * D);

    // Cache up to 2 uint4 packs (16 elements/thread -> covers D <= 8192 at 512 threads) in registers
    uint4 x_reg[2];
    float sum_sq = 0.0f;
    int r_cnt = 0;
    for (int i = tid; i < D8; i += blockDim.x) {
        uint4 pack = x8[i];
        if (r_cnt < 2) x_reg[r_cnt] = pack;
        ++r_cnt;
        const T* vals = reinterpret_cast<const T*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { float fv = to_float<T>(vals[j]); sum_sq += fv * fv; }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (wid == 0) {
        float total = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    int idx_r = 0;
    for (int i = tid; i < D8; i += blockDim.x) {
        uint4 xp = (idx_r < 2) ? x_reg[idx_r] : x8[i];
        ++idx_r;
        uint4 wp = w8[i], yp;
        const T* xv = reinterpret_cast<const T*>(&xp);
        const T* wv = reinterpret_cast<const T*>(&wp);
        T* yv = reinterpret_cast<T*>(&yp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) yv[j] = from_float<T>(to_float<T>(xv[j]) * inv_rms * to_float<T>(wv[j]));
        y8[i] = yp;
    }
}

// ---------------------------------------------------------------------------
// 2b. fused_add_rmsnorm: Single-pass (residual + x) + register-cached vec8 RMSNorm
// ---------------------------------------------------------------------------
template <typename T>
__global__ void fused_add_rmsnorm_vec8_kernel(
    const T* __restrict__ x, const T* __restrict__ r, const T* __restrict__ w,
    T* __restrict__ h_out, T* __restrict__ y, int D, float eps
) {
    const int row = blockIdx.x, tid = threadIdx.x, D8 = D >> 3;
    const size_t off = static_cast<size_t>(row) * D;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + off);
    const uint4* r8 = reinterpret_cast<const uint4*>(r + off);
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    uint4* h8 = reinterpret_cast<uint4*>(h_out + off);
    uint4* y8 = reinterpret_cast<uint4*>(y + off);

    uint4 h_reg[2];
    float sum_sq = 0.0f;
    int r_cnt = 0;
    for (int i = tid; i < D8; i += blockDim.x) {
        uint4 xp = x8[i], rp = r8[i], hp;
        const T* xv = reinterpret_cast<const T*>(&xp);
        const T* rv = reinterpret_cast<const T*>(&rp);
        T* hv = reinterpret_cast<T*>(&hp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = to_float<T>(xv[j]) + to_float<T>(rv[j]);
            sum_sq += fv * fv;
            hv[j] = from_float<T>(fv);
        }
        h8[i] = hp;
        if (r_cnt < 2) h_reg[r_cnt] = hp;
        ++r_cnt;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (wid == 0) {
        float total = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    int idx_r = 0;
    for (int i = tid; i < D8; i += blockDim.x) {
        uint4 hp = (idx_r < 2) ? h_reg[idx_r] : h8[i];
        ++idx_r;
        uint4 wp = w8[i], yp;
        const T* hv = reinterpret_cast<const T*>(&hp);
        const T* wv = reinterpret_cast<const T*>(&wp);
        T* yv = reinterpret_cast<T*>(&yp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) yv[j] = from_float<T>(to_float<T>(hv[j]) * inv_rms * to_float<T>(wv[j]));
        y8[i] = yp;
    }
}

// ---------------------------------------------------------------------------
// 2c. fused_swiglu: 128-bit vec8 SiLU(gate) * up on concatenated [rows, 2*I]
// ---------------------------------------------------------------------------
template <typename T>
__global__ void fused_swiglu_vec8_kernel(const T* __restrict__ gate_up, T* __restrict__ out, int rows, int I8) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * I8) return;
    const int row = idx / I8, c = idx - row * I8;
    const uint4* g8 = reinterpret_cast<const uint4*>(gate_up) + static_cast<size_t>(row) * (I8 << 1);
    const uint4 gp = g8[c], up = g8[I8 + c];
    uint4 op;
    const T* gv = reinterpret_cast<const T*>(&gp);
    const T* uv = reinterpret_cast<const T*>(&up);
    T* ov = reinterpret_cast<T*>(&op);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = to_float<T>(gv[j]);
        ov[j] = from_float<T>((g / (1.0f + __expf(-g))) * to_float<T>(uv[j]));
    }
    reinterpret_cast<uint4*>(out)[idx] = op;
}

// ---------------------------------------------------------------------------
// 3. fused_rope: Zero-copy strided RoPE (interleaved=true MLA & false Indexer)
// ---------------------------------------------------------------------------
template <typename T, typename CT, bool INTERLEAVED>
__global__ void fused_rope_kernel(
    const T* __restrict__ x, const CT* __restrict__ cos_tab, const CT* __restrict__ sin_tab,
    const int64_t* __restrict__ positions, T* __restrict__ y,
    int H, int D, int64_t sx_t, int64_t sx_h, int total_pairs
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    const int half = D >> 1, pair = idx % half, th = idx / half, t = th / H, h = th % H;
    const int64_t pos = positions[t];
    const float c = to_float<CT>(cos_tab[pos * half + pair]);
    const float s = to_float<CT>(sin_tab[pos * half + pair]);

    const size_t ib = static_cast<size_t>(t) * sx_t + static_cast<size_t>(h) * sx_h;
    const size_t ob = static_cast<size_t>(th) * D;
    const size_t o1 = INTERLEAVED ? (pair << 1) : pair;
    const size_t o2 = INTERLEAVED ? (o1 + 1) : (half + pair);
    const float x1 = to_float<T>(x[ib + o1]), x2 = to_float<T>(x[ib + o2]);
    y[ob + o1] = from_float<T>(x1 * c - x2 * s);
    y[ob + o2] = from_float<T>(x1 * s + x2 * c);
}

// ---------------------------------------------------------------------------
// 4. fp8_gemv_vec16: M=1..8 128-bit coalesced block-FP8 GEMV (1 warp / row, 4 warps / block)
//    Reads each 16-FP8 weight pack ONCE into registers and amortizes across BM rows!
// ---------------------------------------------------------------------------
template <typename T, int BM>
__global__ void fp8_gemv_vec16_kernel(
    const T* __restrict__ x, const uint8_t* __restrict__ w_fp8, const float* __restrict__ w_scale,
    T* __restrict__ out, int N, int K, int stride_sn, bool per_row_scale
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int n_blk = per_row_scale ? n : (n >> 7);
    const uint8_t* w_row = w_fp8 + static_cast<size_t>(n) * K;
    const float* s_row = w_scale + static_cast<size_t>(n_blk) * stride_sn;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 512) {
        const int k = k0 + (lane << 4);
        if (k < K) {
            const float s = s_row[k >> 7];
            const uint4 w16 = *reinterpret_cast<const uint4*>(w_row + k);
            const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&w16);
            float wf[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) cvt_fp8x2_to_float2(w2[j], wf[2 * j], wf[2 * j + 1]);

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                const T* xm = x + static_cast<size_t>(m) * K + k;
                const uint4 x_lo = *reinterpret_cast<const uint4*>(xm);
                const uint4 x_hi = *reinterpret_cast<const uint4*>(xm + 8);
                const T* xlo_v = reinterpret_cast<const T*>(&x_lo);
                const T* xhi_v = reinterpret_cast<const T*>(&x_hi);
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dot += wf[j] * to_float<T>(xlo_v[j]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dot += wf[8 + j] * to_float<T>(xhi_v[j]);
                acc[m] += dot * s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float tot = warp_reduce_sum(acc[m]);
        if (lane == 0) out[static_cast<size_t>(m) * N + n] = from_float<T>(tot);
    }
}

// ---------------------------------------------------------------------------
// 5. fp8_absorb_q & fp8_absorb_o: Native 128x128 FP8 kv_b_proj Matrix Absorption
//    kv_b_fp8 layout: [H * 256, 512] where head h has W_uk[128,512] (scale row 2h)
//    followed by W_uv[128,512] (scale row 2h+1). Exact 128x128 block alignment!
// ---------------------------------------------------------------------------
template <typename T>
__global__ void fp8_absorb_q_kernel(
    const T* __restrict__ q_nope, const uint8_t* __restrict__ kv_b_fp8, const float* __restrict__ kv_b_scale,
    T* __restrict__ q_abs, int H
) {
    // Grid: (H, B), Block: 128 threads -> each thread loads 1 coalesced uint32 (4 consecutive FP8 cols) per d!
    const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    __shared__ float s_q[128];
    __shared__ float s_sc[4];
    s_q[tid] = to_float<T>(q_nope[(static_cast<size_t>(b) * H + h) * 128 + tid]);
    if (tid < 4) s_sc[tid] = kv_b_scale[(2 * h) * 4 + tid];
    __syncthreads();

    const uint32_t* w4 = reinterpret_cast<const uint32_t*>(kv_b_fp8 + static_cast<size_t>(h * 256) * 512);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 4
    for (int d = 0; d < 128; ++d) {
        const float qv = s_q[d];
        const uint32_t pack = w4[d * 128 + tid];
        float f0, f1, f2, f3;
        cvt_fp8x2_to_float2(static_cast<uint16_t>(pack & 0xFFFFu), f0, f1);
        cvt_fp8x2_to_float2(static_cast<uint16_t>(pack >> 16), f2, f3);
        a0 += qv * f0; a1 += qv * f1; a2 += qv * f2; a3 += qv * f3;
    }
    const float sc = s_sc[tid >> 5];
    T* out_ptr = q_abs + (static_cast<size_t>(b) * H + h) * 512 + (tid << 2);
    out_ptr[0] = from_float<T>(a0 * sc); out_ptr[1] = from_float<T>(a1 * sc);
    out_ptr[2] = from_float<T>(a2 * sc); out_ptr[3] = from_float<T>(a3 * sc);
}

template <typename T>
__global__ void fp8_absorb_o_kernel(
    const T* __restrict__ o_lat, const uint8_t* __restrict__ kv_b_fp8, const float* __restrict__ kv_b_scale,
    T* __restrict__ attn_out, int H
) {
    // Grid: (H * 32, B), Block: 128 threads (4 warps -> 4 output v rows per block).
    // 32 lanes x 16 FP8 = 512 -> SINGLE coalesced uint4 load per lane, ZERO K-loop!
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hv = blockIdx.x * 4 + wid;
    const int h = hv >> 7;
    const int v = hv & 127;
    const int b = blockIdx.y;

    const T* o_ptr = o_lat + (static_cast<size_t>(b) * H + h) * 512 + (lane << 4);
    const uint8_t* w_ptr = kv_b_fp8 + static_cast<size_t>(h * 256 + 128 + v) * 512 + (lane << 4);
    const float s = kv_b_scale[(2 * h + 1) * 4 + (lane >> 3)];

    const uint4 w16 = *reinterpret_cast<const uint4*>(w_ptr);
    const uint4 o_lo = *reinterpret_cast<const uint4*>(o_ptr);
    const uint4 o_hi = *reinterpret_cast<const uint4*>(o_ptr + 8);
    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&w16);
    const T* olo_v = reinterpret_cast<const T*>(&o_lo);
    const T* ohi_v = reinterpret_cast<const T*>(&o_hi);

    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float f0, f1;
        cvt_fp8x2_to_float2(w2[j], f0, f1);
        dot += f0 * to_float<T>(olo_v[2 * j]) + f1 * to_float<T>(olo_v[2 * j + 1]);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float f0, f1;
        cvt_fp8x2_to_float2(w2[4 + j], f0, f1);
        dot += f0 * to_float<T>(ohi_v[2 * j]) + f1 * to_float<T>(ohi_v[2 * j + 1]);
    }
    float total = warp_reduce_sum(dot * s);
    if (lane == 0) attn_out[(static_cast<size_t>(b) * H + h) * 128 + v] = from_float<T>(total);
}

} // namespace

// ---------------------------------------------------------------------------
// PyBind Entrypoints (all bound to at::cuda::getCurrentCUDAStream())
// ---------------------------------------------------------------------------
torch::Tensor fast_topk_cuda(torch::Tensor scores, int64_t k) {
    TORCH_CHECK(scores.is_cuda() && scores.dtype() == torch::kFloat32 && scores.dim() == 2);
    scores = scores.contiguous();
    const int B = static_cast<int>(scores.size(0)), L = static_cast<int>(scores.size(1));
    const int K = static_cast<int>(std::min<int64_t>(k, L));
    auto out = torch::empty({B, K}, scores.options().dtype(torch::kInt32));
    if (B > 0 && K > 0) {
        fast_topk_kernel<<<B, 512, 0, at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(), out.data_ptr<int32_t>(), L, K);
    }
    return out;
}

torch::Tensor fused_rmsnorm_cuda(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && x.size(-1) % 8 == 0);
    auto orig = x.sizes();
    const int D = static_cast<int>(orig.back());
    auto x2d = x.reshape({-1, D}).contiguous(), w = weight.contiguous(), y = torch::empty_like(x2d);
    const int rows = static_cast<int>(x2d.size(0)), threads = (D >= 2048) ? 512 : 256;
    if (rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (x2d.dtype() == torch::kBFloat16)
            fused_rmsnorm_vec8_kernel<__nv_bfloat16><<<rows, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x2d.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), D, static_cast<float>(eps));
        else
            fused_rmsnorm_vec8_kernel<__half><<<rows, threads, 0, stream>>>(reinterpret_cast<const __half*>(x2d.data_ptr()), reinterpret_cast<const __half*>(w.data_ptr()), reinterpret_cast<__half*>(y.data_ptr()), D, static_cast<float>(eps));
    }
    return y.view(orig);
}

torch::Tensor fused_rope_cuda(torch::Tensor x, torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor positions, bool interleaved) {
    TORCH_CHECK(x.is_cuda() && (x.dim() == 2 || x.dim() == 3) && x.stride(-1) == 1);
    auto pos_c = positions.contiguous();
    auto y = torch::empty(x.sizes(), x.options());
    const int T = static_cast<int>(x.size(0));
    const int H = (x.dim() == 3) ? static_cast<int>(x.size(1)) : 1;
    const int D = static_cast<int>(x.size(-1));
    const int64_t sx_t = x.stride(0), sx_h = (x.dim() == 3) ? x.stride(1) : 0;
    const int total_pairs = T * H * (D >> 1);
    const int blocks = (total_pairs + 255) >> 8;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (total_pairs > 0) {
        const bool f32_tab = (cos_tab.dtype() == torch::kFloat32);
        #define LAUNCH_ROPE(T_, CT_) \
            if (interleaved) fused_rope_kernel<T_, CT_, true><<<blocks, 256, 0, stream>>>(reinterpret_cast<const T_*>(x.data_ptr()), reinterpret_cast<const CT_*>(cos_tab.data_ptr()), reinterpret_cast<const CT_*>(sin_tab.data_ptr()), pos_c.data_ptr<int64_t>(), reinterpret_cast<T_*>(y.data_ptr()), H, D, sx_t, sx_h, total_pairs); \
            else fused_rope_kernel<T_, CT_, false><<<blocks, 256, 0, stream>>>(reinterpret_cast<const T_*>(x.data_ptr()), reinterpret_cast<const CT_*>(cos_tab.data_ptr()), reinterpret_cast<const CT_*>(sin_tab.data_ptr()), pos_c.data_ptr<int64_t>(), reinterpret_cast<T_*>(y.data_ptr()), H, D, sx_t, sx_h, total_pairs)
        if (x.dtype() == torch::kBFloat16) {
            if (f32_tab) { LAUNCH_ROPE(__nv_bfloat16, float); } else { LAUNCH_ROPE(__nv_bfloat16, __nv_bfloat16); }
        } else {
            if (f32_tab) { LAUNCH_ROPE(__half, float); } else { LAUNCH_ROPE(__half, __half); }
        }
        #undef LAUNCH_ROPE
    }
    return y;
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_cuda(torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda() && x.size(-1) % 8 == 0);
    auto orig = x.sizes();
    const int D = static_cast<int>(orig.back());
    auto x2d = x.reshape({-1, D}).contiguous(), r2d = residual.reshape({-1, D}).contiguous(), w = weight.contiguous();
    auto h_out = torch::empty_like(x2d), y = torch::empty_like(x2d);
    const int rows = static_cast<int>(x2d.size(0)), threads = (D >= 2048) ? 512 : 256;
    if (rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (x2d.dtype() == torch::kBFloat16)
            fused_add_rmsnorm_vec8_kernel<__nv_bfloat16><<<rows, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x2d.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(r2d.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), D, static_cast<float>(eps));
        else
            fused_add_rmsnorm_vec8_kernel<__half><<<rows, threads, 0, stream>>>(reinterpret_cast<const __half*>(x2d.data_ptr()), reinterpret_cast<const __half*>(r2d.data_ptr()), reinterpret_cast<const __half*>(w.data_ptr()), reinterpret_cast<__half*>(h_out.data_ptr()), reinterpret_cast<__half*>(y.data_ptr()), D, static_cast<float>(eps));
    }
    return {y.view(orig), h_out.view(orig)};
}

torch::Tensor fused_swiglu_cuda(torch::Tensor gate_up) {
    TORCH_CHECK(gate_up.is_cuda() && gate_up.size(-1) % 16 == 0);
    auto orig = gate_up.sizes().vec();
    const int I = static_cast<int>(orig.back()) >> 1;
    orig.back() = I;
    auto g2d = gate_up.reshape({-1, I << 1}).contiguous();
    const int rows = static_cast<int>(g2d.size(0)), I8 = I >> 3;
    auto out = torch::empty({rows, I}, g2d.options());
    if (rows > 0 && I8 > 0) {
        const int blocks = (rows * I8 + 255) >> 8;
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (g2d.dtype() == torch::kBFloat16)
            fused_swiglu_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(g2d.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, I8);
        else
            fused_swiglu_vec8_kernel<__half><<<blocks, 256, 0, stream>>>(reinterpret_cast<const __half*>(g2d.data_ptr()), reinterpret_cast<__half*>(out.data_ptr()), rows, I8);
    }
    return out.view(orig);
}

torch::Tensor fp8_gemv_cuda(torch::Tensor x, torch::Tensor w_fp8, torch::Tensor w_scale) {
    const int M = static_cast<int>(x.size(0));
    TORCH_CHECK(x.is_cuda() && M >= 1 && M <= 8 && x.size(1) % 16 == 0);
    const int N = static_cast<int>(w_fp8.size(0)), K = static_cast<int>(w_fp8.size(1));
    const int stride_sn = static_cast<int>(w_scale.stride(0));
    const bool per_row = (static_cast<int>(w_scale.size(0)) == N);
    auto out = torch::empty({M, N}, x.options());
    const int blocks = (N + 3) >> 2;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    #define LAUNCH_GEMV(T_, BM_) \
        fp8_gemv_vec16_kernel<T_, BM_><<<blocks, 128, 0, stream>>>(reinterpret_cast<const T_*>(x.data_ptr()), reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()), w_scale.data_ptr<float>(), reinterpret_cast<T_*>(out.data_ptr()), N, K, stride_sn, per_row)
    #define DISPATCH_BM(T_) \
        switch (M) { \
            case 1: LAUNCH_GEMV(T_, 1); break; case 2: LAUNCH_GEMV(T_, 2); break; \
            case 3: LAUNCH_GEMV(T_, 3); break; case 4: LAUNCH_GEMV(T_, 4); break; \
            case 5: LAUNCH_GEMV(T_, 5); break; case 6: LAUNCH_GEMV(T_, 6); break; \
            case 7: LAUNCH_GEMV(T_, 7); break; default: LAUNCH_GEMV(T_, 8); break; \
        }
    if (x.dtype() == torch::kBFloat16) { DISPATCH_BM(__nv_bfloat16); }
    else { DISPATCH_BM(__half); }
    #undef DISPATCH_BM
    #undef LAUNCH_GEMV
    return out;
}

torch::Tensor fp8_absorb_q_cuda(torch::Tensor q_nope, torch::Tensor kv_b_fp8, torch::Tensor kv_b_scale) {
    TORCH_CHECK(q_nope.is_cuda() && q_nope.size(2) == 128);
    auto q_c = q_nope.contiguous();
    const int B = static_cast<int>(q_c.size(0)), H = static_cast<int>(q_c.size(1));
    auto out = torch::empty({B, H, 512}, q_c.options());
    dim3 grid(H, B);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (q_c.dtype() == torch::kBFloat16)
        fp8_absorb_q_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()), reinterpret_cast<const uint8_t*>(kv_b_fp8.data_ptr()), kv_b_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H);
    else
        fp8_absorb_q_kernel<__half><<<grid, 128, 0, stream>>>(reinterpret_cast<const __half*>(q_c.data_ptr()), reinterpret_cast<const uint8_t*>(kv_b_fp8.data_ptr()), kv_b_scale.data_ptr<float>(), reinterpret_cast<__half*>(out.data_ptr()), H);
    return out;
}

torch::Tensor fp8_absorb_o_cuda(torch::Tensor o_lat, torch::Tensor kv_b_fp8, torch::Tensor kv_b_scale) {
    TORCH_CHECK(o_lat.is_cuda() && o_lat.size(2) == 512);
    auto o_c = o_lat.contiguous();
    const int B = static_cast<int>(o_c.size(0)), H = static_cast<int>(o_c.size(1));
    auto out = torch::empty({B, H, 128}, o_c.options());
    dim3 grid(H * 32, B);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (o_c.dtype() == torch::kBFloat16)
        fp8_absorb_o_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(o_c.data_ptr()), reinterpret_cast<const uint8_t*>(kv_b_fp8.data_ptr()), kv_b_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H);
    else
        fp8_absorb_o_kernel<__half><<<grid, 128, 0, stream>>>(reinterpret_cast<const __half*>(o_c.data_ptr()), reinterpret_cast<const uint8_t*>(kv_b_fp8.data_ptr()), kv_b_scale.data_ptr<float>(), reinterpret_cast<__half*>(out.data_ptr()), H);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fast_topk", &fast_topk_cuda, "8-bit 4-pass Radix-Histogram exact Top-K (CUDA)");
    m.def("fused_rmsnorm", &fused_rmsnorm_cuda, "128-bit vectorized fused RMSNorm (CUDA)");
    m.def("fused_add_rmsnorm", &fused_add_rmsnorm_cuda, "Single-pass fused Residual-Add + RMSNorm (CUDA)");
    m.def("fused_swiglu", &fused_swiglu_cuda, "128-bit vectorized fused SwiGLU on [*, 2*I] (CUDA)");
    m.def("fused_rope", &fused_rope_cuda, "Single-kernel interleaved/half-split RoPE (CUDA)");
    m.def("fp8_gemv", &fp8_gemv_cuda, "128-bit coalesced multi-row block-FP8 GEMV for M=1..8 (CUDA)");
    m.def("fp8_absorb_q", &fp8_absorb_q_cuda, "Native FP8 kv_b_proj W_uk absorption (CUDA)");
    m.def("fp8_absorb_o", &fp8_absorb_o_cuda, "Native FP8 kv_b_proj W_uv absorption (CUDA)");
}
