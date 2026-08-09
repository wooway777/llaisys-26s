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
    size_t q_len,
    size_t kv_len,
    size_t n_heads,
    size_t n_kv_heads,
    size_t head_dim,
    size_t value_dim,
    float scale) {

    size_t group_size =
        n_heads / n_kv_heads;

    size_t past_len =
        kv_len - q_len;

    std::vector<float> scores(kv_len);

    for (size_t q_pos = 0;
         q_pos < q_len;
         ++q_pos) {

        size_t valid_kv_len =
            past_len + q_pos + 1;

        for (size_t q_head = 0;
             q_head < n_heads;
             ++q_head) {

            size_t kv_head =
                q_head / group_size;

            float max_score =-std::numeric_limits<float>::infinity();
            for (size_t k_pos = 0;
                 k_pos < valid_kv_len;
                 ++k_pos) {

                float score = 0.0f;

                for (size_t dim = 0;
                     dim < head_dim;
                     ++dim) {

                    size_t q_index =
                        (q_pos * n_heads + q_head)
                        * head_dim
                        + dim;

                    size_t k_index =
                        (k_pos * n_kv_heads + kv_head)
                        * head_dim
                        + dim;
                    float q_value =
                        llaisys::utils::cast<float>(
                            q[q_index]);
                    float k_value =
                        llaisys::utils::cast<float>(
                            k[k_index]);
                    score += q_value * k_value;
                }
                score *= scale;
                scores[k_pos] = score;
                if (score > max_score) {
                    max_score = score;
                }
            }
            float sum_exp = 0.0f;
            for (size_t k_pos = 0;
                 k_pos < valid_kv_len;
                 ++k_pos) {
                float exp_score =
                    std::exp(
                        scores[k_pos] - max_score);
                scores[k_pos] = exp_score;
                sum_exp += exp_score;
            }
            for (size_t k_pos = 0;
                 k_pos < valid_kv_len;
                 ++k_pos) {

                scores[k_pos] /= sum_exp;
            }
            for (size_t value_idx = 0;
                 value_idx < value_dim;
                 ++value_idx) {
                float attn_value = 0.0f;
                for (size_t k_pos = 0;
                     k_pos < valid_kv_len;
                     ++k_pos) {

                    size_t v_index =
                        (k_pos * n_kv_heads + kv_head)
                        * value_dim
                        + value_idx;
                    float v_value =
                        llaisys::utils::cast<float>(
                            v[v_index]);

                    attn_value +=
                        scores[k_pos] * v_value;
                }
                size_t out_index =
                    (q_pos * n_heads + q_head)
                    * value_dim
                    + value_idx;
                attn_val[out_index] =
                    llaisys::utils::cast<T>(
                        attn_value);
            }
        }
    }
}

namespace llaisys::ops::cpu {
    void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v, llaisysDataType_t type, size_t q_len, size_t kv_len, size_t n_heads, size_t n_kv_heads, size_t head_dim, size_t value_dim, float scale) {
        switch (type) {
        case LLAISYS_DTYPE_F32:
            return self_attention_(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q),
                                   reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
        case LLAISYS_DTYPE_BF16:
            return self_attention_(reinterpret_cast<bf16_t *>(attn_val), reinterpret_cast<const bf16_t *>(q),
                                   reinterpret_cast<const bf16_t *>(k), reinterpret_cast<const bf16_t *>(v), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
        case LLAISYS_DTYPE_F16:
            return self_attention_(reinterpret_cast<fp16_t *>(attn_val), reinterpret_cast<const fp16_t *>(q),
                                   reinterpret_cast<const fp16_t *>(k), reinterpret_cast<const fp16_t *>(v), q_len, kv_len, n_heads, n_kv_heads, head_dim, value_dim, scale);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }
}