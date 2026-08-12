#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <algorithm>
#include <vector>

template <typename T>
void self_attention_(T *attn_val, const T *q, const T *k, const T *v,
                     size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd,
                     float scale) {
    size_t n_head_groups = nh / nkvh;

    // Allocate temporary buffers for scores and softmax
    // Process each query head separately to save memory
    std::vector<float> scores(qlen * kvlen);
    std::vector<float> softmax_scores(qlen * kvlen);

    for (size_t qh = 0; qh < nh; qh++) {
        size_t kvh = qh / n_head_groups;

        // Step 1: Compute Q * K^T * scale
        for (size_t qi = 0; qi < qlen; qi++) {
            for (size_t kj = 0; kj < kvlen; kj++) {
                float dot = 0.0f;
                for (size_t d = 0; d < hd; d++) {
                    float qv = llaisys::utils::cast<float>(q[qi * nh * hd + qh * hd + d]);
                    float kv_ = llaisys::utils::cast<float>(k[kj * nkvh * hd + kvh * hd + d]);
                    dot += qv * kv_;
                }
                scores[qi * kvlen + kj] = dot * scale;
            }
        }

        // Step 2: Apply causal mask and softmax per row
        // Causal: position qi can only attend to positions <= (kvlen - qlen + qi)
        ptrdiff_t offset = static_cast<ptrdiff_t>(kvlen) - static_cast<ptrdiff_t>(qlen);
        for (size_t qi = 0; qi < qlen; qi++) {
            // Find max for numerical stability
            float max_val = -std::numeric_limits<float>::infinity();
            ptrdiff_t max_kj = std::min(static_cast<ptrdiff_t>(kvlen),
                                        static_cast<ptrdiff_t>(qi) + offset + 1);
            for (ptrdiff_t kj = 0; kj < max_kj; kj++) {
                max_val = std::max(max_val, scores[qi * kvlen + kj]);
            }

            // Compute exp and sum
            float sum_exp = 0.0f;
            for (ptrdiff_t kj = 0; kj < max_kj; kj++) {
                float s = std::exp(scores[qi * kvlen + kj] - max_val);
                softmax_scores[qi * kvlen + kj] = s;
                sum_exp += s;
            }

            // Normalize and zero out masked positions
            for (size_t kj = 0; kj < kvlen; kj++) {
                if (static_cast<ptrdiff_t>(kj) <= max_kj - 1) {
                    softmax_scores[qi * kvlen + kj] /= sum_exp;
                } else {
                    softmax_scores[qi * kvlen + kj] = 0.0f;
                }
            }
        }

        // Step 3: Compute attention output = softmax_scores * V
        for (size_t qi = 0; qi < qlen; qi++) {
            for (size_t d = 0; d < hd; d++) {
                float sum = 0.0f;
                for (size_t kj = 0; kj < kvlen; kj++) {
                    float sv = llaisys::utils::cast<float>(v[kj * nkvh * hd + kvh * hd + d]);
                    sum += softmax_scores[qi * kvlen + kj] * sv;
                }
                attn_val[qi * nh * hd + qh * hd + d] = llaisys::utils::cast<T>(sum);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t type,
                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t hd,
                    float scale) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val),
                               reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k),
                               reinterpret_cast<const float *>(v),
                               qlen, kvlen, nh, nkvh, hd, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val),
                               reinterpret_cast<const llaisys::bf16_t *>(q),
                               reinterpret_cast<const llaisys::bf16_t *>(k),
                               reinterpret_cast<const llaisys::bf16_t *>(v),
                               qlen, kvlen, nh, nkvh, hd, scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val),
                               reinterpret_cast<const llaisys::fp16_t *>(q),
                               reinterpret_cast<const llaisys::fp16_t *>(k),
                               reinterpret_cast<const llaisys::fp16_t *>(v),
                               qlen, kvlen, nh, nkvh, hd, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
