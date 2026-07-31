#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <limits>
#include <vector>

template <typename T>
void self_attention_(
    T *out,
    const T *query,
    const T *key,
    const T *value,
    size_t query_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t query_dim,
    size_t value_dim,
    float scale) {
    const size_t heads_per_kv_head = num_heads / num_kv_heads;

    // 重复使用该缓冲区，保存当前 Query Head 的注意力分数。
    std::vector<float> scores(kv_len);

    for (size_t q_pos = 0; q_pos < query_len; ++q_pos) {
        // q 对应整个 KV 上下文末尾的 query_len 个位置。
        const size_t allowed_keys = kv_len - query_len + q_pos + 1;

        for (size_t q_head = 0; q_head < num_heads; ++q_head) {
            // repeat_interleave 对应的 GQA Head 映射。
            const size_t kv_head = q_head / heads_per_kv_head;

            float max_score = -std::numeric_limits<float>::infinity();

            // 计算 QK^T * scale，并施加因果掩码。
            for (size_t k_pos = 0; k_pos < allowed_keys; ++k_pos) {
                float dot = 0.0f;

                for (size_t d = 0; d < query_dim; ++d) {
                    const size_t q_index =
                        (q_pos * num_heads + q_head) * query_dim + d;

                    const size_t k_index =
                        (k_pos * num_kv_heads + kv_head) * query_dim + d;

                    dot +=
                        llaisys::utils::cast<float>(query[q_index])
                        * llaisys::utils::cast<float>(key[k_index]);
                }

                const float score = dot * scale;
                scores[k_pos] = score;

                if (score > max_score) {
                    max_score = score;
                }
            }

            // 使用减去最大值的方式计算稳定 Softmax。
            float exp_sum = 0.0f;

            for (size_t k_pos = 0; k_pos < allowed_keys; ++k_pos) {
                scores[k_pos] = std::exp(scores[k_pos] - max_score);

                exp_sum += scores[k_pos];
            }

            for (size_t value_col = 0; value_col < value_dim; ++value_col) {
                float result = 0.0f;

                for (size_t k_pos = 0; k_pos < allowed_keys; ++k_pos) {
                    const size_t v_index = (k_pos * num_kv_heads + kv_head) * value_dim + value_col;

                    const float probability = scores[k_pos] / exp_sum;

                    result += probability * llaisys::utils::cast<float>(value[v_index]);
                }

                const size_t out_index = (q_pos * num_heads + q_head) * value_dim + value_col;

                out[out_index] = llaisys::utils::cast<T>(result);
            }
        }
    }
}

namespace llaisys::ops::cpu {

void self_attention(
    std::byte *out,
    const std::byte *query,
    const std::byte *key,
    const std::byte *value,
    llaisysDataType_t type,
    size_t query_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t query_dim,
    size_t value_dim,
    float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(query),
            reinterpret_cast<const float *>(key),
            reinterpret_cast<const float *>(value),
            query_len,
            kv_len,
            num_heads,
            num_kv_heads,
            query_dim,
            value_dim,
            scale);

    case LLAISYS_DTYPE_F16:
        return self_attention_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(query),
            reinterpret_cast<const llaisys::fp16_t *>(key),
            reinterpret_cast<const llaisys::fp16_t *>(value),
            query_len,
            kv_len,
            num_heads,
            num_kv_heads,
            query_dim,
            value_dim,
            scale);

    case LLAISYS_DTYPE_BF16:
        return self_attention_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(query),
            reinterpret_cast<const llaisys::bf16_t *>(key),
            reinterpret_cast<const llaisys::bf16_t *>(value),
            query_len,
            kv_len,
            num_heads,
            num_kv_heads,
            query_dim,
            value_dim,
            scale);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
