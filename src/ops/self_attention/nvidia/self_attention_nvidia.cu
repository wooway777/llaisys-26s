#include "self_attention_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cfloat>

// Simplified CUDA self-attention kernel
// For production, this should use Flash Attention or cuDNN
template <typename T>
__global__ void self_attention_kernel(T *attn_val, const T *q, const T *k, const T *v,
                                      float scale, size_t qlen, size_t kvlen,
                                      size_t nh, size_t nkvh, size_t d) {
    // Each thread handles one (query_pos, head) pair
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nh;

    if (idx < total) {
        size_t qi = idx / nh;
        size_t h = idx % nh;
        size_t n_rep = nh / nkvh;
        size_t kvh = h / n_rep;

        const T *q_vec = q + (qi * nh + h) * d;
        T *out_vec = attn_val + (qi * nh + h) * d;

        // Compute attention scores
        size_t causal_limit = qi + (kvlen - qlen) + 1;

        float max_score = -FLT_MAX;
        float scores[4096]; // Assume max kvlen <= 4096 for shared memory

        for (size_t kj = 0; kj < kvlen && kj < 4096; kj++) {
            if (kj >= causal_limit) {
                scores[kj] = -FLT_MAX;
            } else {
                const T *k_vec = k + (kj * nkvh + kvh) * d;
                float dot = 0.0f;
                for (size_t dd = 0; dd < d; dd++) {
                    dot += llaisys::utils::cast<float>(q_vec[dd]) * llaisys::utils::cast<float>(k_vec[dd]);
                }
                scores[kj] = dot * scale;
            }
            if (scores[kj] > max_score) {
                max_score = scores[kj];
            }
        }

        // Softmax
        float sum_exp = 0.0f;
        for (size_t kj = 0; kj < kvlen && kj < 4096; kj++) {
            scores[kj] = expf(scores[kj] - max_score);
            sum_exp += scores[kj];
        }
        for (size_t kj = 0; kj < kvlen && kj < 4096; kj++) {
            scores[kj] /= sum_exp;
        }

        // Weighted sum of values
        for (size_t dd = 0; dd < d; dd++) {
            float val = 0.0f;
            for (size_t kj = 0; kj < kvlen && kj < 4096; kj++) {
                const T *v_vec = v + (kj * nkvh + kvh) * d;
                val += scores[kj] * llaisys::utils::cast<float>(v_vec[dd]);
            }
            out_vec[dd] = llaisys::utils::cast<T>(val);
        }
    }
}

namespace llaisys::ops::nvidia {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t dtype, float scale,
                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t d) {
    size_t total = qlen * nh;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        self_attention_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
            scale, qlen, kvlen, nh, nkvh, d);
        break;
    case LLAISYS_DTYPE_F16:
        self_attention_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<fp16_t *>(attn_val), reinterpret_cast<const fp16_t *>(q),
            reinterpret_cast<const fp16_t *>(k), reinterpret_cast<const fp16_t *>(v),
            scale, qlen, kvlen, nh, nkvh, d);
        break;
    case LLAISYS_DTYPE_BF16:
        self_attention_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<bf16_t *>(attn_val), reinterpret_cast<const bf16_t *>(q),
            reinterpret_cast<const bf16_t *>(k), reinterpret_cast<const bf16_t *>(v),
            scale, qlen, kvlen, nh, nkvh, d);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
