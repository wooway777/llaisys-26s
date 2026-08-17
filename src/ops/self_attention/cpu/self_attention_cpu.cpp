#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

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
    size_t num_query_heads,
    size_t num_kv_heads,
    size_t qk_dim,
    size_t value_dim,
    float scale
) {
    const size_t past_len = total_len - query_len;

    const size_t group_size =
        num_query_heads / num_kv_heads;

    for (size_t query_index = 0;
         query_index < query_len;
         ++query_index) {

        const size_t allowed_len =
            past_len + query_index + 1;

        for (size_t query_head = 0;
             query_head < num_query_heads;
             ++query_head) {

            const size_t kv_head =
                query_head / group_size;

            std::vector<float> probabilities(allowed_len);

            float max_score =
                std::numeric_limits<float>::lowest();

            const size_t query_offset =
                (query_index * num_query_heads + query_head)
                * qk_dim;

            // 第一遍：QK 点积，并寻找最大 score。
            for (size_t key_index = 0;
                 key_index < allowed_len;
                 ++key_index) {

                const size_t key_offset =
                    (key_index * num_kv_heads + kv_head)
                    * qk_dim;

                float score = 0.0f;

                for (size_t dim = 0; dim < qk_dim; ++dim) {
                    const float query_value =
                        llaisys::utils::cast<float>(
                            q[query_offset + dim]
                        );

                    const float key_value =
                        llaisys::utils::cast<float>(
                            k[key_offset + dim]
                        );

                    score += query_value * key_value;
                }

                score *= scale;
                probabilities[key_index] = score;

                if (score > max_score) {
                    max_score = score;
                }
            }

            // 第二遍：stable softmax。
            float exponential_sum = 0.0f;

            for (size_t key_index = 0;
                 key_index < allowed_len;
                 ++key_index) {

                const float exponential =
                    std::exp(
                        probabilities[key_index] - max_score
                    );

                probabilities[key_index] = exponential;
                exponential_sum += exponential;
            }

            for (size_t key_index = 0;
                 key_index < allowed_len;
                 ++key_index) {

                probabilities[key_index] /= exponential_sum;
            }

            // 第三遍：softmax 概率加权 V。
            const size_t output_offset =
                (query_index * num_query_heads + query_head)
                * value_dim;

            for (size_t value_index = 0;
                 value_index < value_dim;
                 ++value_index) {

                float result = 0.0f;

                for (size_t key_index = 0;
                     key_index < allowed_len;
                     ++key_index) {

                    const size_t value_offset =
                        (key_index * num_kv_heads + kv_head)
                            * value_dim
                        + value_index;

                    const float value =
                        llaisys::utils::cast<float>(
                            v[value_offset]
                        );

                    result +=
                        probabilities[key_index] * value;
                }

                attn_val[output_offset + value_index] =
                    llaisys::utils::cast<T>(result);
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
    llaisysDataType_t dtype,
    size_t query_len,
    size_t total_len,
    size_t num_query_heads,
    size_t num_kv_heads,
    size_t qk_dim,
    size_t value_dim,
    float scale
) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            query_len,
            total_len,
            num_query_heads,
            num_kv_heads,
            qk_dim,
            value_dim,
            scale
        );

    case LLAISYS_DTYPE_F16:
        return self_attention_(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            query_len,
            total_len,
            num_query_heads,
            num_kv_heads,
            qk_dim,
            value_dim,
            scale
        );

    case LLAISYS_DTYPE_BF16:
        return self_attention_(
            reinterpret_cast<llaisys::bf16_t *>(attn_val),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            query_len,
            total_len,
            num_query_heads,
            num_kv_heads,
            qk_dim,
            value_dim,
            scale
        );

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu