#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

template <typename T>
void self_attention_(T *out, const T *q, const T *k, const T *v, size_t qlen, size_t kvlen, size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale) {
    size_t group_size = n_heads / n_kv_heads;
    std::vector<float> scores(kvlen);

    for (size_t qi = 0; qi < qlen; ++qi) {
        size_t max_kv_pos = kvlen - qlen + qi;

        for (size_t head = 0; head < n_heads; ++head) {
            size_t kv_head = head / group_size;

            float max_score = -INFINITY;

            for (size_t ki = 0; ki <= max_kv_pos; ++ki) {
                float dot = 0.0f;

                for (size_t d = 0; d < head_dim; ++d) {
                    float q_val = llaisys::utils::cast<float>(q[(qi * n_heads + head) * head_dim + d]);
                    float k_val = llaisys::utils::cast<float>(k[(ki * n_kv_heads + kv_head) * head_dim + d]);
                    dot += q_val * k_val;
                }

                float score = dot * scale;
                scores[ki] = score;
                max_score = std::max(max_score, score);
            }

            float exp_sum = 0.0f;
            for (size_t ki = 0; ki <= max_kv_pos; ++ki) {
                scores[ki] = std::exp(scores[ki] - max_score);
                exp_sum += scores[ki];
            }

            for (size_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;

                for (size_t ki = 0; ki <= max_kv_pos; ++ki) {
                    float prob = scores[ki] / exp_sum;
                    float v_val = llaisys::utils::cast<float>(v[(ki * n_kv_heads + kv_head) * head_dim + d]);
                    acc += prob * v_val;
                }

                out[(qi * n_heads + head) * head_dim + d] = llaisys::utils::cast<T>(acc);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v, llaisysDataType_t type, size_t qlen, size_t kvlen, size_t n_heads, size_t n_kv_heads, size_t head_dim, float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            qlen,
            kvlen,
            n_heads,
            n_kv_heads,
            head_dim,
            scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            qlen,
            kvlen,
            n_heads,
            n_kv_heads,
            head_dim,
            scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            qlen,
            kvlen,
            n_heads,
            n_kv_heads,
            head_dim,
            scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu