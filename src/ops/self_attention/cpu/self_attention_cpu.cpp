#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

template <typename T>
void self_attention_(T *attn_val, const T *q, const T *k, const T *v, const float scale, size_t seq_len, size_t n_head, size_t nkv_head, size_t d, size_t dv, size_t total_len) {
    size_t group_size = n_head / nkv_head;
    ptrdiff_t offset = static_cast<ptrdiff_t>(total_len) - static_cast<ptrdiff_t>(seq_len);
    std::vector<float> scores(total_len);
    std::function<float(T)> cast = llaisys::utils::cast<float, T>;
    for (size_t i = 0; i < seq_len; i++) {
        ptrdiff_t last_key = offset + static_cast<ptrdiff_t>(i);
        if (last_key < 0) continue;
        size_t num_keys = std::min(static_cast<size_t>(last_key + 1), total_len);

        for (size_t h = 0; h < n_head; h++) {
            size_t kvh = h / group_size;
            const T *q_h = q + h * d + i * n_head * d; // [i, h, *]
            const T *k_h = k + kvh * d; // [*, kvh, *]
            const T *v_h = v + kvh * dv; // [*, kvh, *]
            float max_score = -INFINITY;
            for (size_t j = 0; j < num_keys; j++) {
                const T *k_cur = k_h + j * nkv_head * d; // [j, kvh, *]
                float s = 0;
                for (size_t dd = 0; dd < d; dd++) {
                    // q[i, h, dd] * k[j, kvh, dd]
                    s += cast(q_h[dd]) * cast(k_cur[dd]);
                }
                scores[j] = s * scale;
                max_score = std::max(max_score, scores[j]);
            }
            float sum = 0;
            for (size_t j = 0; j < num_keys; j++) {
                scores[j] = std::exp(scores[j] - max_score);
                sum += scores[j];
            }
            for (size_t od = 0; od < dv; od++) {
                float acc = 0;
                for (size_t j = 0; j < num_keys; j++) {
                    acc += scores[j] * cast(v_h[j * nkv_head * dv + od]); // v[j, kvh, od]
                }
                attn_val[i * n_head * dv + h * dv + od] = llaisys::utils::cast<T>(acc / sum); // attn_val[i, h, od]
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, std::byte *q, std::byte *k, std::byte *v, llaisysDataType_t type, float scale, size_t seq_len, size_t n_head, size_t nkv_head, size_t d, size_t dv, size_t total_len) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q), reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v), scale, seq_len, n_head, nkv_head, d, dv, total_len);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val), reinterpret_cast<const llaisys::bf16_t *>(q), reinterpret_cast<const llaisys::bf16_t *>(k), reinterpret_cast<const llaisys::bf16_t *>(v), scale, seq_len, n_head, nkv_head, d, dv, total_len);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val), reinterpret_cast<const llaisys::fp16_t *>(q), reinterpret_cast<const llaisys::fp16_t *>(k), reinterpret_cast<const llaisys::fp16_t *>(v), scale, seq_len, n_head, nkv_head, d, dv, total_len);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
