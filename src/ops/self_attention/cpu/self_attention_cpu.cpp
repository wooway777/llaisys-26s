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
  size_t q_len,
  size_t kv_len,
  size_t n_heads,
  size_t kv_heads,
  size_t head_dim,
  size_t value_dim,
  float scale
) {
  const size_t queries_per_kv_head = n_heads / kv_heads;
  const size_t cache_len = kv_len - q_len;
  std::vector<float> scores(kv_len);

  for (size_t query_index = 0; query_index < q_len; query_index++) {
    const size_t visible_kv_len = cache_len + query_index + 1;
    for (size_t query_head = 0; query_head < n_heads; query_head++) {
      const size_t kv_head = query_head / queries_per_kv_head;
      const T *q_ptr = q + (query_index * n_heads + query_head) * head_dim;

      float max_score = -std::numeric_limits<float>::infinity();
      for (size_t key_index = 0; key_index < visible_kv_len; key_index++) {
        const T *k_ptr = k + (key_index * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (size_t dim = 0; dim < head_dim; dim++)
          dot += llaisys::utils::cast<float>(q_ptr[dim]) * llaisys::utils::cast<float>(k_ptr[dim]);
        scores[key_index] = dot * scale;
        max_score = std::max(max_score, scores[key_index]);
      }
      float score_sum = 0.0f;
      for (size_t key_index = 0; key_index < visible_kv_len; key_index++) {
        scores[key_index] = std::exp(scores[key_index] - max_score);
        score_sum += scores[key_index];
      }
      T *out_ptr = attn_val + (query_index * n_heads + query_head) * value_dim;
      for (size_t value_index = 0; value_index < value_dim; value_index++) {
        float output = 0.0f;
        for (size_t key_index = 0; key_index < visible_kv_len; key_index++) {
          const T *v_ptr = v + (key_index * kv_heads + kv_head) * value_dim;
          output += (scores[key_index] / score_sum) * llaisys::utils::cast<float>(v_ptr[value_index]);
        }
        out_ptr[value_index] = llaisys::utils::cast<T>(output);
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
    size_t q_len,
    size_t kv_len,
    size_t n_heads,
    size_t kv_heads,
    size_t head_dim,
    size_t value_dim,
    float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            q_len,
            kv_len,
            n_heads,
            kv_heads,
            head_dim,
            value_dim,
            scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            q_len,
            kv_len,
            n_heads,
            kv_heads,
            head_dim,
            value_dim,
            scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(
            reinterpret_cast<llaisys::bf16_t *>(attn_val),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            q_len,
            kv_len,
            n_heads,
            kv_heads,
            head_dim,
            value_dim,
            scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu