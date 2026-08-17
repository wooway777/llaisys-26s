#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <limits>
#include <vector>

template <typename T>
void self_attention_(T *attn_val, const T *q, const T *k, const T *v, size_t qlen, size_t kvlen, size_t nh,
                     size_t nkvh, size_t head_dim, float scale) {
    size_t gqa_group = nh / nkvh;
    std::vector<float> scores(kvlen);
    for (size_t l = 0; l < qlen; l++) {
        for (size_t h = 0; h < nh; h++) {
            size_t kvh = h / gqa_group;
            // scores with causal mask: query l attends to kv position j <= l + (kvlen - qlen)
            float max_score = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < kvlen; j++) {
                if (j > l + kvlen - qlen) {
                    scores[j] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                float acc = 0.0f;
                for (size_t d = 0; d < head_dim; d++) {
                    acc += llaisys::utils::cast<float>(q[(l * nh + h) * head_dim + d])
                           * llaisys::utils::cast<float>(k[(j * nkvh + kvh) * head_dim + d]);
                }
                scores[j] = acc * scale;
                if (scores[j] > max_score) {
                    max_score = scores[j];
                }
            }
            // softmax
            float sum = 0.0f;
            for (size_t j = 0; j < kvlen; j++) {
                scores[j] = std::exp(scores[j] - max_score);
                sum += scores[j];
            }
            // weighted sum of values
            for (size_t d = 0; d < head_dim; d++) {
                float acc = 0.0f;
                for (size_t j = 0; j < kvlen; j++) {
                    acc += scores[j] / sum
                           * llaisys::utils::cast<float>(v[(j * nkvh + kvh) * head_dim + d]);
                }
                attn_val[(l * nh + h) * head_dim + d] = llaisys::utils::cast<T>(acc);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t type, size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t head_dim,
                    float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v), qlen, kvlen,
                               nh, nkvh, head_dim, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val),
                               reinterpret_cast<const llaisys::bf16_t *>(q),
                               reinterpret_cast<const llaisys::bf16_t *>(k),
                               reinterpret_cast<const llaisys::bf16_t *>(v), qlen, kvlen, nh, nkvh, head_dim, scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val),
                               reinterpret_cast<const llaisys::fp16_t *>(q),
                               reinterpret_cast<const llaisys::fp16_t *>(k),
                               reinterpret_cast<const llaisys::fp16_t *>(v), qlen, kvlen, nh, nkvh, head_dim, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
