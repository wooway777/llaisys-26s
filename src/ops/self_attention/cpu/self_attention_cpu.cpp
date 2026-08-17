#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

template <typename T>
float as_float(T value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<float>(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
T from_float(float value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<T>(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
void self_attention_(
    T *attn_val,
    const T *q,
    const T *k,
    const T *v,
    size_t query_length,
    size_t kv_length,
    size_t query_head_count,
    size_t kv_head_count,
    size_t key_dimension,
    size_t value_dimension,
    float scale) {
    const size_t query_heads_per_kv_head = query_head_count / kv_head_count;
    const size_t cached_prefix_length = kv_length - query_length;
    std::vector<float> attention_weights(kv_length);

    for (size_t query_position = 0; query_position < query_length; ++query_position) {
        const size_t visible_kv_length = cached_prefix_length + query_position + 1;

        for (size_t query_head = 0; query_head < query_head_count; ++query_head) {
            const size_t kv_head = query_head / query_heads_per_kv_head;
            const T *query_vector =
                q + (query_position * query_head_count + query_head) * key_dimension;

            float maximum_score = -std::numeric_limits<float>::infinity();
            for (size_t key_position = 0; key_position < visible_kv_length; ++key_position) {
                const T *key_vector =
                    k + (key_position * kv_head_count + kv_head) * key_dimension;
                float score = 0.0f;

                for (size_t feature = 0; feature < key_dimension; ++feature) {
                    score += as_float(query_vector[feature]) * as_float(key_vector[feature]);
                }

                score *= scale;
                attention_weights[key_position] = score;
                maximum_score = std::max(maximum_score, score);
            }

            float exponential_sum = 0.0f;
            for (size_t key_position = 0; key_position < visible_kv_length; ++key_position) {
                const float weight = std::exp(attention_weights[key_position] - maximum_score);
                attention_weights[key_position] = weight;
                exponential_sum += weight;
            }

            const float inverse_sum = 1.0f / exponential_sum;
            T *output_vector =
                attn_val
                + (query_position * query_head_count + query_head) * value_dimension;

            for (size_t value_feature = 0; value_feature < value_dimension; ++value_feature) {
                float output = 0.0f;
                for (size_t key_position = 0; key_position < visible_kv_length; ++key_position) {
                    const T *value_vector =
                        v + (key_position * kv_head_count + kv_head) * value_dimension;
                    output += attention_weights[key_position] * inverse_sum
                        * as_float(value_vector[value_feature]);
                }
                output_vector[value_feature] = from_float<T>(output);
            }
        }
    }
}

} // namespace

namespace llaisys::ops::cpu {

void self_attention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    llaisysDataType_t dtype,
    size_t query_length,
    size_t kv_length,
    size_t query_head_count,
    size_t kv_head_count,
    size_t key_dimension,
    size_t value_dimension,
    float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            query_length,
            kv_length,
            query_head_count,
            kv_head_count,
            key_dimension,
            value_dimension,
            scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(
            reinterpret_cast<fp16_t *>(attn_val),
            reinterpret_cast<const fp16_t *>(q),
            reinterpret_cast<const fp16_t *>(k),
            reinterpret_cast<const fp16_t *>(v),
            query_length,
            kv_length,
            query_head_count,
            kv_head_count,
            key_dimension,
            value_dimension,
            scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(
            reinterpret_cast<bf16_t *>(attn_val),
            reinterpret_cast<const bf16_t *>(q),
            reinterpret_cast<const bf16_t *>(k),
            reinterpret_cast<const bf16_t *>(v),
            query_length,
            kv_length,
            query_head_count,
            kv_head_count,
            key_dimension,
            value_dimension,
            scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
