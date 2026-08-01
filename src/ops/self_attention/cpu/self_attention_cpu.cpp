#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

template <typename T>
void self_attention_(T *attn_val, const T *q, const T *k, const T *v,
                     size_t query_length, size_t key_length, size_t query_heads,
                     size_t key_heads, size_t head_dim, size_t value_dim, float scale) {
    const size_t heads_per_kv = query_heads / key_heads;
    const size_t query_offset = key_length - query_length;
    std::vector<float> scores(key_length);

    for (size_t query_index = 0; query_index < query_length; query_index++) {
        for (size_t query_head = 0; query_head < query_heads; query_head++) {
            const size_t key_head = query_head / heads_per_kv;
            const T *query_vector = q + (query_index * query_heads + query_head) * head_dim;
            float max_score = -std::numeric_limits<float>::infinity();

            for (size_t key_index = 0; key_index < key_length; key_index++) {
                if (key_index > query_offset + query_index) {
                    scores[key_index] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const T *key_vector = k + (key_index * key_heads + key_head) * head_dim;
                float score = 0.0f;
                for (size_t dim = 0; dim < head_dim; dim++) {
                    score += llaisys::utils::cast<float>(query_vector[dim])
                             * llaisys::utils::cast<float>(key_vector[dim]);
                }
                scores[key_index] = score * scale;
                max_score = std::max(max_score, scores[key_index]);
            }

            float denominator = 0.0f;
            for (size_t key_index = 0; key_index < key_length; key_index++) {
                if (std::isinf(scores[key_index]) && scores[key_index] < 0.0f) {
                    continue;
                }
                scores[key_index] = std::exp(scores[key_index] - max_score);
                denominator += scores[key_index];
            }

            T *output = attn_val + (query_index * query_heads + query_head) * value_dim;
            const float inv_denominator = denominator == 0.0f ? 0.0f : 1.0f / denominator;
            for (size_t value_index = 0; value_index < value_dim; value_index++) {
                float result = 0.0f;
                for (size_t key_index = 0; key_index < key_length; key_index++) {
                    if (std::isinf(scores[key_index]) && scores[key_index] < 0.0f) {
                        continue;
                    }
                    const T *value_vector = v + (key_index * key_heads + key_head) * value_dim;
                    result += scores[key_index] * inv_denominator
                              * llaisys::utils::cast<float>(value_vector[value_index]);
                }
                output[value_index] = llaisys::utils::cast<T>(result);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t dtype,
                    size_t query_length, size_t key_length, size_t query_heads,
                    size_t key_heads, size_t head_dim, size_t value_dim, float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<fp16_t *>(attn_val), reinterpret_cast<const fp16_t *>(q),
                               reinterpret_cast<const fp16_t *>(k), reinterpret_cast<const fp16_t *>(v),
                               query_length, key_length, query_heads, key_heads, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
                               query_length, key_length, query_heads, key_heads, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<bf16_t *>(attn_val), reinterpret_cast<const bf16_t *>(q),
                               reinterpret_cast<const bf16_t *>(k), reinterpret_cast<const bf16_t *>(v),
                               query_length, key_length, query_heads, key_heads, head_dim, value_dim, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
