#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

template <typename T>
void self_attention_(T *out,
                     const T *query,
                     const T *key,
                     const T *value,
                     size_t query_length,
                     size_t key_length,
                     size_t query_heads,
                     size_t key_value_heads,
                     size_t query_key_dimension,
                     size_t value_dimension,
                     float scale) {
    const size_t heads_per_group = query_heads / key_value_heads;
    const size_t prefix_length = key_length - query_length;
    std::vector<float> scores(key_length);

    for (size_t query_token = 0; query_token < query_length; ++query_token) {
        const size_t maximum_key = prefix_length + query_token;
        for (size_t query_head = 0; query_head < query_heads; ++query_head) {
            const size_t key_value_head = query_head / heads_per_group;
            const size_t query_offset =
                (query_token * query_heads + query_head) * query_key_dimension;

            float maximum_score = -std::numeric_limits<float>::infinity();
            for (size_t key_token = 0; key_token <= maximum_key; ++key_token) {
                const size_t key_offset =
                    (key_token * key_value_heads + key_value_head)
                    * query_key_dimension;
                float score = 0.0f;
                for (size_t dimension = 0;
                     dimension < query_key_dimension;
                     ++dimension) {
                    score += llaisys::utils::cast<float>(
                                 query[query_offset + dimension])
                        * llaisys::utils::cast<float>(
                              key[key_offset + dimension]);
                }
                score *= scale;
                scores[key_token] = score;
                maximum_score = std::max(maximum_score, score);
            }

            float exponential_sum = 0.0f;
            for (size_t key_token = 0; key_token <= maximum_key; ++key_token) {
                scores[key_token] =
                    std::exp(scores[key_token] - maximum_score);
                exponential_sum += scores[key_token];
            }

            const size_t output_offset =
                (query_token * query_heads + query_head) * value_dimension;
            for (size_t dimension = 0; dimension < value_dimension; ++dimension) {
                float result = 0.0f;
                for (size_t key_token = 0;
                     key_token <= maximum_key;
                     ++key_token) {
                    const size_t value_offset =
                        (key_token * key_value_heads + key_value_head)
                        * value_dimension;
                    result += scores[key_token]
                        * llaisys::utils::cast<float>(
                              value[value_offset + dimension]);
                }
                out[output_offset + dimension] =
                    llaisys::utils::cast<T>(result / exponential_sum);
            }
        }
    }
}

} // namespace

namespace llaisys::ops::cpu {
void self_attention(std::byte *out,
                    const std::byte *query,
                    const std::byte *key,
                    const std::byte *value,
                    llaisysDataType_t dtype,
                    size_t query_length,
                    size_t key_length,
                    size_t query_heads,
                    size_t key_value_heads,
                    size_t query_key_dimension,
                    size_t value_dimension,
                    float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(out),
                               reinterpret_cast<const float *>(query),
                               reinterpret_cast<const float *>(key),
                               reinterpret_cast<const float *>(value),
                               query_length, key_length, query_heads,
                               key_value_heads, query_key_dimension,
                               value_dimension, scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<fp16_t *>(out),
                               reinterpret_cast<const fp16_t *>(query),
                               reinterpret_cast<const fp16_t *>(key),
                               reinterpret_cast<const fp16_t *>(value),
                               query_length, key_length, query_heads,
                               key_value_heads, query_key_dimension,
                               value_dimension, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<bf16_t *>(out),
                               reinterpret_cast<const bf16_t *>(query),
                               reinterpret_cast<const bf16_t *>(key),
                               reinterpret_cast<const bf16_t *>(value),
                               query_length, key_length, query_heads,
                               key_value_heads, query_key_dimension,
                               value_dimension, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
