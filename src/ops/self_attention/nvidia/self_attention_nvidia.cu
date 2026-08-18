#include "self_attention_nvidia.cuh"
#include "../../nvidia_common.cuh"

#include <cmath>
#include <limits>

namespace {
template <typename T>
__global__ void selfAttentionKernel(T *attn_val,
                                    const T *q,
                                    const T *k,
                                    const T *v,
                                    size_t qlen,
                                    size_t kvlen,
                                    size_t nhead,
                                    size_t nkvhead,
                                    size_t head_dim,
                                    size_t value_dim,
                                    float scale) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nhead * value_dim;
    if (idx >= total) {
        return;
    }

    size_t d_out = idx % value_dim;
    size_t head = (idx / value_dim) % nhead;
    size_t token = idx / (value_dim * nhead);
    size_t kv_head = head / (nhead / nkvhead);
    size_t prefix = kvlen - qlen;
    size_t visible = prefix + token + 1;

    float max_score = -INFINITY;
    for (size_t k_idx = 0; k_idx < visible; ++k_idx) {
        float score = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            float q_val = llaisys::ops::nvidia::toFloat(q[token * nhead * head_dim + head * head_dim + d]);
            float k_val = llaisys::ops::nvidia::toFloat(k[k_idx * nkvhead * head_dim + kv_head * head_dim + d]);
            score += q_val * k_val;
        }
        score *= scale;
        if (score > max_score) {
            max_score = score;
        }
    }

    float sum_exp = 0.0f;
    float weighted_sum = 0.0f;
    for (size_t k_idx = 0; k_idx < visible; ++k_idx) {
        float score = 0.0f;
        for (size_t d = 0; d < head_dim; ++d) {
            float q_val = llaisys::ops::nvidia::toFloat(q[token * nhead * head_dim + head * head_dim + d]);
            float k_val = llaisys::ops::nvidia::toFloat(k[k_idx * nkvhead * head_dim + kv_head * head_dim + d]);
            score += q_val * k_val;
        }
        float prob = expf(score * scale - max_score);
        sum_exp += prob;
        weighted_sum += prob * llaisys::ops::nvidia::toFloat(v[k_idx * nkvhead * value_dim + kv_head * value_dim + d_out]);
    }
    attn_val[idx] = llaisys::ops::nvidia::fromFloat<T>(weighted_sum / sum_exp);
}

template <typename T>
void launch(T *attn_val,
            const T *q,
            const T *k,
            const T *v,
            size_t qlen,
            size_t kvlen,
            size_t nhead,
            size_t nkvhead,
            size_t head_dim,
            size_t value_dim,
            float scale) {
    int block = 256;
    size_t total = qlen * nhead * value_dim;
    selfAttentionKernel<<<llaisys::ops::nvidia::gridSize(total, block), block>>>(
        attn_val, q, k, v, qlen, kvlen, nhead, nkvhead, head_dim, value_dim, scale);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}
} // namespace

namespace llaisys::ops::nvidia {
void self_attention(std::byte *attn_val,
                    const std::byte *q,
                    const std::byte *k,
                    const std::byte *v,
                    llaisysDataType_t type,
                    size_t qlen,
                    size_t kvlen,
                    size_t nhead,
                    size_t nkvhead,
                    size_t head_dim,
                    size_t value_dim,
                    float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q), reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v), qlen, kvlen, nhead, nkvhead, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_F16:
        return launch(reinterpret_cast<llaisys::fp16_t *>(attn_val), reinterpret_cast<const llaisys::fp16_t *>(q), reinterpret_cast<const llaisys::fp16_t *>(k), reinterpret_cast<const llaisys::fp16_t *>(v), qlen, kvlen, nhead, nkvhead, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_BF16:
        return launch(reinterpret_cast<llaisys::bf16_t *>(attn_val), reinterpret_cast<const llaisys::bf16_t *>(q), reinterpret_cast<const llaisys::bf16_t *>(k), reinterpret_cast<const llaisys::bf16_t *>(v), qlen, kvlen, nhead, nkvhead, head_dim, value_dim, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
