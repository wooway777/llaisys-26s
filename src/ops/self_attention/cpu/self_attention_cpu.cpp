#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace llaisys::ops::cpu {
template <typename T>
static void self_attention_(T *attn_val, const T *q, const T *k, const T *v,
                            size_t query_len, size_t kv_len, size_t num_heads,
                            size_t num_kv_heads, size_t head_dim, size_t value_dim, float scale) {
    const size_t heads_per_kv = num_heads / num_kv_heads;
#ifdef _OPENMP
#pragma omp parallel for collapse(2)
#endif
    for (ptrdiff_t query = 0; query < static_cast<ptrdiff_t>(query_len); ++query) {
        for (ptrdiff_t head = 0; head < static_cast<ptrdiff_t>(num_heads); ++head) {
            const size_t query_idx = static_cast<size_t>(query);
            const size_t head_idx = static_cast<size_t>(head);
            const size_t kv_head = head_idx / heads_per_kv;
            const size_t visible_keys = kv_len - query_len + query_idx + 1;
            std::vector<float> scores(visible_keys);
            float max_score = -std::numeric_limits<float>::infinity();

            const T *query_data = q + (query_idx * num_heads + head_idx) * head_dim;
            for (size_t key = 0; key < visible_keys; ++key) {
                const T *key_data = k + (key * num_kv_heads + kv_head) * head_dim;
                float score = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    score += utils::cast<float>(query_data[d]) * utils::cast<float>(key_data[d]);
                }
                score *= scale;
                scores[key] = score;
                max_score = std::max(max_score, score);
            }

            float denominator = 0.0f;
            for (float &score : scores) {
                score = std::exp(score - max_score);
                denominator += score;
            }

            T *output = attn_val + (query_idx * num_heads + head_idx) * value_dim;
            for (size_t d = 0; d < value_dim; ++d) {
                float value = 0.0f;
                for (size_t key = 0; key < visible_keys; ++key) {
                    const T *value_data = v + (key * num_kv_heads + kv_head) * value_dim;
                    value += (scores[key] / denominator) * utils::cast<float>(value_data[d]);
                }
                output[d] = utils::cast<T>(value);
            }
        }
    }
}

void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t dtype, size_t query_len, size_t kv_len, size_t num_heads,
                    size_t num_kv_heads, size_t head_dim, size_t value_dim, float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
                               query_len, kv_len, num_heads, num_kv_heads, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<fp16_t *>(attn_val), reinterpret_cast<const fp16_t *>(q),
                               reinterpret_cast<const fp16_t *>(k), reinterpret_cast<const fp16_t *>(v),
                               query_len, kv_len, num_heads, num_kv_heads, head_dim, value_dim, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<bf16_t *>(attn_val), reinterpret_cast<const bf16_t *>(q),
                               reinterpret_cast<const bf16_t *>(k), reinterpret_cast<const bf16_t *>(v),
                               query_len, kv_len, num_heads, num_kv_heads, head_dim, value_dim, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
