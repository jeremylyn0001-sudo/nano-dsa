#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

// Order-preserving IEEE-754 float -> uint32 bijection (-inf -> 0x007FFFFF, +inf -> 0xFF800000)
__device__ __forceinline__ uint32_t float_to_ordered(float x) {
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Single-block exact 8-bit 4-pass Radix-Histogram Top-K (zero sorting, CUDA-Graph safe).
// Uses 8-way replicated shared-memory histogram to eliminate atomic bank contention.
__global__ void fast_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_indices,
    int L,
    int K
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = scores + static_cast<size_t>(b) * L;
    int32_t* out = out_indices + static_cast<size_t>(b) * K;

    __shared__ uint32_t hist_rep[8][256];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem_k;
    __shared__ int s_gt_pos;
    __shared__ int s_eq_pos;

    if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_rem_k = K;
        s_gt_pos = 0;
        s_eq_pos = 0;
    }
    __syncthreads();

    const int lane_rep = tid & 7;
    const int L4 = L >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;

        for (int i = tid; i < 8 * 256; i += blockDim.x) {
            hist_rep[i >> 8][i & 255] = 0;
        }
        __syncthreads();

        // Vectorized float4 bulk scan
        for (int i = tid; i < L4; i += blockDim.x) {
            float4 v = row4[i];
            uint32_t k0 = float_to_ordered(v.x);
            uint32_t k1 = float_to_ordered(v.y);
            uint32_t k2 = float_to_ordered(v.z);
            uint32_t k3 = float_to_ordered(v.w);
            if ((k0 & mask) == prefix) atomicAdd(&hist_rep[lane_rep][(k0 >> shift) & 0xFFu], 1u);
            if ((k1 & mask) == prefix) atomicAdd(&hist_rep[lane_rep][(k1 >> shift) & 0xFFu], 1u);
            if ((k2 & mask) == prefix) atomicAdd(&hist_rep[lane_rep][(k2 >> shift) & 0xFFu], 1u);
            if ((k3 & mask) == prefix) atomicAdd(&hist_rep[lane_rep][(k3 >> shift) & 0xFFu], 1u);
        }
        // Tail elements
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
            uint32_t above = 0;
            uint32_t chosen = 0;
            for (int bkt = 255; bkt >= 0; --bkt) {
                uint32_t c = hist[bkt];
                if (static_cast<int>(above + c) >= rem) {
                    chosen = static_cast<uint32_t>(bkt);
                    break;
                }
                above += c;
            }
            s_rem_k = rem - static_cast<int>(above);
            s_prefix = prefix | (chosen << shift);
            s_mask = mask | (0xFFu << shift);
        }
        __syncthreads();
    }

    // Final single-pass extraction: strictly greater -> [0, num_gt), equal -> [num_gt, K)
    const uint32_t thresh = s_prefix;
    const int rem_eq = s_rem_k;
    const int num_gt = K - rem_eq;

    for (int i = tid; i < L4; i += blockDim.x) {
        float4 v = row4[i];
        int base = i << 2;
        uint32_t ks[4] = {
            float_to_ordered(v.x), float_to_ordered(v.y),
            float_to_ordered(v.z), float_to_ordered(v.w)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ks[j] > thresh) {
                int p = atomicAdd(&s_gt_pos, 1);
                if (p < num_gt) out[p] = base + j;
            } else if (ks[j] == thresh) {
                int p = atomicAdd(&s_eq_pos, 1);
                if (p < rem_eq) out[num_gt + p] = base + j;
            }
        }
    }
    for (int i = (L4 << 2) + tid; i < L; i += blockDim.x) {
        uint32_t k = float_to_ordered(row[i]);
        if (k > thresh) {
            int p = atomicAdd(&s_gt_pos, 1);
            if (p < num_gt) out[p] = i;
        } else if (k == thresh) {
            int p = atomicAdd(&s_eq_pos, 1);
            if (p < rem_eq) out[num_gt + p] = i;
        }
    }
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
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <> __device__ __forceinline__ __half from_float<__half>(float v) { return __float2half(v); }

// 128-bit (uint4 = 8 x bf16/fp16) vectorized fused RMSNorm with warp-shuffle reduction
template <typename T>
__global__ void fused_rmsnorm_vec8_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    T* __restrict__ y,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * D);
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    uint4* y8 = reinterpret_cast<uint4*>(y + static_cast<size_t>(row) * D);

    float sum_sq = 0.0f;
    for (int i = tid; i < D8; i += blockDim.x) {
        uint4 pack = x8[i];
        const T* vals = reinterpret_cast<const T*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = to_float<T>(vals[j]);
            sum_sq += fv * fv;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (wid == 0) {
        int n_warps = blockDim.x >> 5;
        float total = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int i = tid; i < D8; i += blockDim.x) {
        uint4 xp = x8[i];
        uint4 wp = w8[i];
        uint4 yp;
        const T* xv = reinterpret_cast<const T*>(&xp);
        const T* wv = reinterpret_cast<const T*>(&wp);
        T* yv = reinterpret_cast<T*>(&yp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            yv[j] = from_float<T>(to_float<T>(xv[j]) * inv_rms * to_float<T>(wv[j]));
        }
        y8[i] = yp;
    }
}

} // namespace

torch::Tensor fast_topk_cuda(torch::Tensor scores, int64_t k) {
    TORCH_CHECK(scores.is_cuda() && scores.dtype() == torch::kFloat32 && scores.dim() == 2);
    scores = scores.contiguous();
    const int B = static_cast<int>(scores.size(0));
    const int L = static_cast<int>(scores.size(1));
    const int K = static_cast<int>(std::min<int64_t>(k, L));
    auto out = torch::empty({B, K}, scores.options().dtype(torch::kInt32));
    if (B > 0 && K > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        fast_topk_kernel<<<B, 512, 0, stream>>>(scores.data_ptr<float>(), out.data_ptr<int32_t>(), L, K);
    }
    return out;
}

torch::Tensor fused_rmsnorm_cuda(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda());
    auto orig_shape = x.sizes();
    int64_t D = orig_shape.back();
    TORCH_CHECK(D % 8 == 0, "D must be a multiple of 8 for vec8 RMSNorm");
    auto x2d = x.reshape({-1, D}).contiguous();
    auto w = weight.contiguous();
    auto y = torch::empty_like(x2d);
    const int rows = static_cast<int>(x2d.size(0));
    const int threads = (D >= 2048) ? 512 : 256;
    if (rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (x2d.dtype() == torch::kBFloat16) {
            fused_rmsnorm_vec8_kernel<__nv_bfloat16><<<rows, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x2d.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
                static_cast<int>(D), static_cast<float>(eps)
            );
        } else if (x2d.dtype() == torch::kFloat16) {
            fused_rmsnorm_vec8_kernel<__half><<<rows, threads, 0, stream>>>(
                reinterpret_cast<const __half*>(x2d.data_ptr()),
                reinterpret_cast<const __half*>(w.data_ptr()),
                reinterpret_cast<__half*>(y.data_ptr()),
                static_cast<int>(D), static_cast<float>(eps)
            );
        } else {
            TORCH_CHECK(false, "fused_rmsnorm_cuda supports bf16/fp16");
        }
    }
    return y.view(orig_shape);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fast_topk", &fast_topk_cuda, "8-bit 4-pass Radix-Histogram exact Top-K (CUDA)");
    m.def("fused_rmsnorm", &fused_rmsnorm_cuda, "128-bit vectorized fused RMSNorm (CUDA)");
}
