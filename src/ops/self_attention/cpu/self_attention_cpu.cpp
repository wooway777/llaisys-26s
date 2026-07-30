#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

template <typename T>
void self_attention_(
    T *attn_val,
    const T *q,
    const T *k,
    const T *v,
    size_t query_len,
    size_t total_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t head_dim,
    size_t value_dim,
    float scale) {

    const size_t heads_per_kv_head = num_heads / num_kv_heads;
    const size_t cached_len = total_len - query_len;
    std::vector<float> scores(total_len);
    std::vector<float> output(value_dim);

    for (size_t query_pos = 0; query_pos < query_len; ++query_pos) {
        const size_t last_key_pos = cached_len + query_pos;

        for (size_t head = 0; head < num_heads; ++head) {
            const size_t kv_head = head / heads_per_kv_head;
            const T *query = q + (query_pos * num_heads + head) * head_dim;
            float max_score = -std::numeric_limits<float>::infinity();

            for (size_t key_pos = 0; key_pos <= last_key_pos; ++key_pos) {
                const T *key = k + (key_pos * num_kv_heads + kv_head) * head_dim;
                float score = 0.0f;

                for (size_t dim = 0; dim < head_dim; ++dim) {
                    score += llaisys::utils::cast<float>(query[dim])
                             * llaisys::utils::cast<float>(key[dim]);
                }

                score *= scale;
                scores[key_pos] = score;
                max_score = std::max(max_score, score);
            }

            float exp_sum = 0.0f;
            for (size_t key_pos = 0; key_pos <= last_key_pos; ++key_pos) {
                scores[key_pos] = std::exp(scores[key_pos] - max_score);
                exp_sum += scores[key_pos];
            }

            std::fill(output.begin(), output.end(), 0.0f);
            for (size_t key_pos = 0; key_pos <= last_key_pos; ++key_pos) {
                const float probability = scores[key_pos] / exp_sum;
                const T *value = v + (key_pos * num_kv_heads + kv_head) * value_dim;

                for (size_t dim = 0; dim < value_dim; ++dim) {
                    output[dim] += probability * llaisys::utils::cast<float>(value[dim]);
                }
            }

            T *result = attn_val + (query_pos * num_heads + head) * value_dim;
            for (size_t dim = 0; dim < value_dim; ++dim) {
                result[dim] = llaisys::utils::cast<T>(output[dim]);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    llaisysDataType_t type,
    size_t query_len,
    size_t total_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t head_dim,
    size_t value_dim,
    float scale) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            query_len,
            total_len,
            num_heads,
            num_kv_heads,
            head_dim,
            value_dim,
            scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(
            reinterpret_cast<llaisys::bf16_t *>(attn_val),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            query_len,
            total_len,
            num_heads,
            num_kv_heads,
            head_dim,
            value_dim,
            scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            query_len,
            total_len,
            num_heads,
            num_kv_heads,
            head_dim,
            value_dim,
            scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
