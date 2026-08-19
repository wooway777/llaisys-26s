#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <limits>
#include <vector>

template <typename T>
static void self_attention_(T *attn_val, const T *q, const T *k, const T *v, float scale,
                            size_t seqlen, size_t nhead, size_t d, size_t total_len,
                            size_t nkvhead, size_t dv) {
    const size_t n_rep = nhead / nkvhead;
    // Causal: query i aligns to absolute position (total_len - seqlen + i).
    const size_t causal_offset = total_len - seqlen;

    std::vector<float> scores(total_len);
    std::vector<float> weights(total_len);

    for (size_t i = 0; i < seqlen; ++i) {
        for (size_t h = 0; h < nhead; ++h) {
            const size_t kv_h = h / n_rep;
            float max_score = -std::numeric_limits<float>::infinity();

            for (size_t j = 0; j < total_len; ++j) {
                float score;
                if (j > i + causal_offset) {
                    score = -std::numeric_limits<float>::infinity();
                } else {
                    float dot = 0.0f;
                    for (size_t dim = 0; dim < d; ++dim) {
                        float qv = llaisys::utils::cast<float>(q[(i * nhead + h) * d + dim]);
                        float kv = llaisys::utils::cast<float>(k[(j * nkvhead + kv_h) * d + dim]);
                        dot += qv * kv;
                    }
                    score = dot * scale;
                }
                scores[j] = score;
                if (score > max_score) {
                    max_score = score;
                }
            }

            float sum = 0.0f;
            for (size_t j = 0; j < total_len; ++j) {
                float val = std::exp(scores[j] - max_score);
                weights[j] = val;
                sum += val;
            }
            for (size_t j = 0; j < total_len; ++j) {
                weights[j] /= sum;
            }

            for (size_t dim = 0; dim < dv; ++dim) {
                float out_val = 0.0f;
                for (size_t j = 0; j < total_len; ++j) {
                    float vv = llaisys::utils::cast<float>(v[(j * nkvhead + kv_h) * dv + dim]);
                    out_val += weights[j] * vv;
                }
                attn_val[(i * nhead + h) * dv + dim] = llaisys::utils::cast<T>(out_val);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    float scale, llaisysDataType_t type, size_t seqlen, size_t nhead, size_t d,
                    size_t total_len, size_t nkvhead, size_t dv) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val),
                               reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k),
                               reinterpret_cast<const float *>(v), scale, seqlen, nhead, d,
                               total_len, nkvhead, dv);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val),
                               reinterpret_cast<const llaisys::bf16_t *>(q),
                               reinterpret_cast<const llaisys::bf16_t *>(k),
                               reinterpret_cast<const llaisys::bf16_t *>(v), scale, seqlen, nhead,
                               d, total_len, nkvhead, dv);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val),
                               reinterpret_cast<const llaisys::fp16_t *>(q),
                               reinterpret_cast<const llaisys::fp16_t *>(k),
                               reinterpret_cast<const llaisys::fp16_t *>(v), scale, seqlen, nhead,
                               d, total_len, nkvhead, dv);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
