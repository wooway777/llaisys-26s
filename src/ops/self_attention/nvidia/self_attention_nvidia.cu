#include "self_attention_nvidia.hpp"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>
#include <math_constants.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace llaisys::ops::nvidia {

// Debug dumps; dormant unless LLAISYS_DEBUG_SA=1 is set.
static float sa_to_float(float v) { return v; }
static float sa_to_float(__half v) { return __half2float(v); }
static float sa_to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
static void sa_dump(const char* tag, const T* p, size_t n) {
    if (!getenv("LLAISYS_DEBUG_SA")) return;
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    printf("%s: ", tag);
    for (size_t i = 0; i < n; ++i) printf("%.5f ", sa_to_float(h[i]));
    printf("\n");
}

// scores[i * total_len + j] = scale * <q[i, h], k[j, kv_h]>
// q: [seqlen, nhead, d], k: [total_len, nkvhead, d]
template <typename T>
__global__ void qk_scores_kernel(const T* q, const T* k, T* scores,
                                 size_t seqlen, size_t nhead, size_t nkvhead,
                                 size_t total_len, size_t d, size_t h, size_t kv_h,
                                 float scale) {
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t total = seqlen * total_len;
    if (idx >= total) return;
    const size_t i = idx / total_len;
    const size_t j = idx - i * total_len;
    const T* qrow = q + (i * nhead + h) * d;
    const T* krow = k + (j * nkvhead + kv_h) * d;
    float acc = 0.0f;
    for (size_t l = 0; l < d; ++l) {
        acc += static_cast<float>(qrow[l]) * static_cast<float>(krow[l]);
    }
    scores[idx] = static_cast<T>(acc * scale);
}

// Causal mask + softmax, in place. scores is row-major [seqlen, total_len].
template <typename T>
__global__ void mask_softmax_kernel(T* scores, size_t seqlen, size_t total_len, size_t causal_offset) {
    int i = blockIdx.x;
    if (i >= seqlen) return;

    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    extern __shared__ float shared[];

    float max_val = -FLT_MAX;
    for (int j = tid; j < total_len; j += block_size) {
        float val = static_cast<float>(scores[i * total_len + j]);
        if (j > i + causal_offset) {
            val = -CUDART_INF_F;
        }
        if (val > max_val) max_val = val;
    }
    shared[tid] = max_val;
    __syncthreads();
    int s = 1;
    while (s < block_size) s <<= 1;
    for (; s > 0; s >>= 1) {
        if (tid < s && tid + s < block_size) {
            if (shared[tid + s] > shared[tid]) shared[tid] = shared[tid + s];
        }
        __syncthreads();
    }
    max_val = shared[0];
    __syncthreads();

    float sum = 0.0f;
    for (int j = tid; j < total_len; j += block_size) {
        float val = static_cast<float>(scores[i * total_len + j]);
        if (j > i + causal_offset) {
            val = -CUDART_INF_F;
        }
        float exp_val = expf(val - max_val);
        scores[i * total_len + j] = static_cast<T>(exp_val);
        sum += exp_val;
    }
    shared[tid] = sum;
    __syncthreads();
    s = 1;
    while (s < block_size) s <<= 1;
    for (; s > 0; s >>= 1) {
        if (tid < s && tid + s < block_size) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    sum = shared[0];
    __syncthreads();

    float inv_sum = 1.0f / sum;
    for (int j = tid; j < total_len; j += block_size) {
        if (j > i + causal_offset) {
            scores[i * total_len + j] = static_cast<T>(0.0f);
        } else {
            float val = static_cast<float>(scores[i * total_len + j]);
            scores[i * total_len + j] = static_cast<T>(val * inv_sum);
        }
    }
}

// out[(i * nhead + h) * dv + dim] = sum_j scores[i * total_len + j] * v[(j * nkvhead + kv_h) * dv + dim]
template <typename T>
__global__ void v_scores_kernel(const T* v, const T* scores, T* out,
                                size_t seqlen, size_t nhead, size_t nkvhead,
                                size_t total_len, size_t dv, size_t h, size_t kv_h) {
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t total = seqlen * dv;
    if (idx >= total) return;
    const size_t i = idx / dv;
    const size_t dim = idx - i * dv;
    const T* srow = scores + i * total_len;
    float acc = 0.0f;
    for (size_t j = 0; j < total_len; ++j) {
        acc += static_cast<float>(srow[j]) * static_cast<float>(v[(j * nkvhead + kv_h) * dv + dim]);
    }
    out[(i * nhead + h) * dv + dim] = static_cast<T>(acc);
}

void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    float scale, llaisysDataType_t type,
                    size_t seqlen, size_t nhead, size_t d,
                    size_t total_len, size_t nkvhead, size_t dv) {
    if (seqlen == 0 || total_len == 0 || d == 0 || dv == 0) return;

    const size_t causal_offset = total_len - seqlen;
    const size_t n_rep = nhead / nkvhead;
    const size_t elem_size = utils::dsize(type);

    std::byte* scores_buf = nullptr;
    if (cudaMalloc(&scores_buf, seqlen * total_len * elem_size) != cudaSuccess || !scores_buf) {
        return;
    }

    const int threads = 256;
    const size_t score_count = seqlen * total_len;
    const int score_grid = static_cast<int>((score_count + threads - 1) / threads);
    const size_t out_count = seqlen * nhead * dv;
    const int out_grid = static_cast<int>((seqlen * dv + threads - 1) / threads);
    const int mask_block = (total_len < 256) ? static_cast<int>(total_len) : 256;
    const size_t shared_mem = mask_block * sizeof(float);

    for (size_t h = 0; h < nhead; ++h) {
        const size_t kv_h = h / n_rep;

        switch (type) {
            case LLAISYS_DTYPE_F32:
                qk_scores_kernel<float><<<score_grid, threads>>>(
                    reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k),
                    reinterpret_cast<float*>(scores_buf), seqlen, nhead, nkvhead,
                    total_len, d, h, kv_h, scale);
                sa_dump("qk_scores", reinterpret_cast<const float*>(scores_buf), score_count);
                break;
            case LLAISYS_DTYPE_F16:
                qk_scores_kernel<__half><<<score_grid, threads>>>(
                    reinterpret_cast<const __half*>(q), reinterpret_cast<const __half*>(k),
                    reinterpret_cast<__half*>(scores_buf), seqlen, nhead, nkvhead,
                    total_len, d, h, kv_h, scale);
                sa_dump("qk_scores", reinterpret_cast<const __half*>(scores_buf), score_count);
                break;
            case LLAISYS_DTYPE_BF16:
                qk_scores_kernel<__nv_bfloat16><<<score_grid, threads>>>(
                    reinterpret_cast<const __nv_bfloat16*>(q), reinterpret_cast<const __nv_bfloat16*>(k),
                    reinterpret_cast<__nv_bfloat16*>(scores_buf), seqlen, nhead, nkvhead,
                    total_len, d, h, kv_h, scale);
                sa_dump("qk_scores", reinterpret_cast<const __nv_bfloat16*>(scores_buf), score_count);
                break;
            default:
                EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }

        switch (type) {
            case LLAISYS_DTYPE_F32:
                mask_softmax_kernel<float><<<seqlen, mask_block, shared_mem>>>(
                    reinterpret_cast<float*>(scores_buf), seqlen, total_len, causal_offset);
                sa_dump("masked_scores", reinterpret_cast<const float*>(scores_buf), score_count);
                break;
            case LLAISYS_DTYPE_F16:
                mask_softmax_kernel<__half><<<seqlen, mask_block, shared_mem>>>(
                    reinterpret_cast<__half*>(scores_buf), seqlen, total_len, causal_offset);
                sa_dump("masked_scores", reinterpret_cast<const __half*>(scores_buf), score_count);
                break;
            case LLAISYS_DTYPE_BF16:
                mask_softmax_kernel<__nv_bfloat16><<<seqlen, mask_block, shared_mem>>>(
                    reinterpret_cast<__nv_bfloat16*>(scores_buf), seqlen, total_len, causal_offset);
                sa_dump("masked_scores", reinterpret_cast<const __nv_bfloat16*>(scores_buf), score_count);
                break;
            default:
                EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }

        switch (type) {
            case LLAISYS_DTYPE_F32:
                v_scores_kernel<float><<<out_grid, threads>>>(
                    reinterpret_cast<const float*>(v), reinterpret_cast<const float*>(scores_buf),
                    reinterpret_cast<float*>(attn_val), seqlen, nhead, nkvhead,
                    total_len, dv, h, kv_h);
                sa_dump("v_out", reinterpret_cast<const float*>(attn_val), out_count);
                break;
            case LLAISYS_DTYPE_F16:
                v_scores_kernel<__half><<<out_grid, threads>>>(
                    reinterpret_cast<const __half*>(v), reinterpret_cast<const __half*>(scores_buf),
                    reinterpret_cast<__half*>(attn_val), seqlen, nhead, nkvhead,
                    total_len, dv, h, kv_h);
                sa_dump("v_out", reinterpret_cast<const __half*>(attn_val), out_count);
                break;
            case LLAISYS_DTYPE_BF16:
                v_scores_kernel<__nv_bfloat16><<<out_grid, threads>>>(
                    reinterpret_cast<const __nv_bfloat16*>(v), reinterpret_cast<const __nv_bfloat16*>(scores_buf),
                    reinterpret_cast<__nv_bfloat16*>(attn_val), seqlen, nhead, nkvhead,
                    total_len, dv, h, kv_h);
                sa_dump("v_out", reinterpret_cast<const __nv_bfloat16*>(attn_val), out_count);
                break;
            default:
                EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }

    cudaFree(scores_buf);
}

} // namespace llaisys::ops::nvidia