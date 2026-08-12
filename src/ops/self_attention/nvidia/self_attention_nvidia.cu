#include "self_attention_nvidia.cuh"
#include "../../../utils.hpp"
#include <cuda_runtime.h>
#include <cfloat>

namespace llaisys::ops::nvidia {

// One thread block per (query_position, query_head) pair
template <typename T>
__global__ void self_attention_kernel(
    T *attn_val, const T *q, const T *k, const T *v,
    size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd, float scale) {

    size_t qi = blockIdx.x;
    size_t qh = blockIdx.y;
    size_t d = threadIdx.x;

    if (qi >= qlen || qh >= nh) return;

    size_t n_head_groups = nh / nkvh;
    size_t kvh = qh / n_head_groups;

    // Compute attention for this (qi, qh) pair across all d dimensions
    // Each thread handles one output dimension

    // Causal mask: qi can attend to positions <= qi + (kvlen - qlen)
    ptrdiff_t offset = static_cast<ptrdiff_t>(kvlen) - static_cast<ptrdiff_t>(qlen);
    ptrdiff_t max_kj = min(static_cast<ptrdiff_t>(kvlen),
                            static_cast<ptrdiff_t>(qi) + offset + 1);

    // Compute max score for numerical stability (one thread does this)
    __shared__ float shared_max;
    __shared__ float shared_sum;

    if (d == 0) {
        float max_val = -FLT_MAX;
        for (ptrdiff_t kj = 0; kj < max_kj; kj++) {
            float dot = 0.0f;
            for (size_t dim = 0; dim < hd; dim++) {
                float qv = llaisys::utils::cast<float>(q[qi * nh * hd + qh * hd + dim]);
                float kv_ = llaisys::utils::cast<float>(k[kj * nkvh * hd + kvh * hd + dim]);
                dot += qv * kv_;
            }
            float score = dot * scale;
            if (score > max_val) max_val = score;
        }
        shared_max = max_val;

        // Compute sum of exp(score - max)
        float sum_exp = 0.0f;
        for (ptrdiff_t kj = 0; kj < max_kj; kj++) {
            float dot = 0.0f;
            for (size_t dim = 0; dim < hd; dim++) {
                float qv = llaisys::utils::cast<float>(q[qi * nh * hd + qh * hd + dim]);
                float kv_ = llaisys::utils::cast<float>(k[kj * nkvh * hd + kvh * hd + dim]);
                dot += qv * kv_;
            }
            sum_exp += expf(dot * scale - max_val);
        }
        shared_sum = sum_exp;
    }
    __syncthreads();

    float max_val = shared_max;
    float sum_exp = shared_sum;

    // Compute weighted sum for this output dimension
    float result = 0.0f;
    for (ptrdiff_t kj = 0; kj < max_kj; kj++) {
        // Compute dot product
        float dot = 0.0f;
        for (size_t dim = 0; dim < hd; dim++) {
            float qv = llaisys::utils::cast<float>(q[qi * nh * hd + qh * hd + dim]);
            float kv_ = llaisys::utils::cast<float>(k[kj * nkvh * hd + kvh * hd + dim]);
            dot += qv * kv_;
        }
        float score = expf(dot * scale - max_val) / sum_exp;
        float vv = llaisys::utils::cast<float>(v[kj * nkvh * hd + kvh * hd + d]);
        result += score * vv;
    }

    attn_val[qi * nh * hd + qh * hd + d] = llaisys::utils::cast<T>(result);
}

void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t type,
                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd,
                    float scale) {
    dim3 blocks(qlen, nh);
    dim3 threads(hd);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        self_attention_kernel<<<blocks, threads>>>(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            qlen, kvlen, nh, nkvh, hd, scale);
        break;
    case LLAISYS_DTYPE_BF16:
        self_attention_kernel<<<blocks, threads>>>(
            reinterpret_cast<llaisys::bf16_t *>(attn_val),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            qlen, kvlen, nh, nkvh, hd, scale);
        break;
    case LLAISYS_DTYPE_F16:
        self_attention_kernel<<<blocks, threads>>>(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            qlen, kvlen, nh, nkvh, hd, scale);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
