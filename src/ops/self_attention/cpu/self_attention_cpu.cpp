#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <cfloat>
#include <vector>

// Self-attention with causal mask and GQA support
// q: [qlen, nh, d], k: [kvlen, nkvh, d], v: [kvlen, nkvh, d]
// attn_val: [qlen, nh, d]
// A = Q * K^T * scale (with causal mask)
// Y = softmax(A) * V
template <typename T>
void self_attention_(T *attn_val, const T *q, const T *k, const T *v,
                     float scale, size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t d) {
    size_t n_rep = nh / nkvh; // GQA repetition factor

    // For each query position
    for (size_t qi = 0; qi < qlen; qi++) {
        // For each head
        for (size_t h = 0; h < nh; h++) {
            size_t kvh = h / n_rep; // corresponding KV head

            const T *q_vec = q + (qi * nh + h) * d;

            // Compute attention scores: A[j] = q * k[j]^T * scale
            // with causal mask: A[j] = -inf if j > qi + (kvlen - qlen)
            // The causal mask allows attending to positions where key index <= query index
            // For causal: key position j is valid if j <= qi + (kvlen - qlen)
            // kvlen - qlen is the offset of the first query position in the key sequence
            size_t causal_limit = qi + (kvlen - qlen) + 1; // number of valid key positions

            // Compute scores and find max for numerical stability
            std::vector<float> scores(kvlen);
            float max_score = -FLT_MAX;

            for (size_t kj = 0; kj < kvlen; kj++) {
                if (kj >= causal_limit) {
                    scores[kj] = -FLT_MAX; // causal mask
                } else {
                    const T *k_vec = k + (kj * nkvh + kvh) * d;
                    float dot = 0.0f;
                    for (size_t dd = 0; dd < d; dd++) {
                        dot += llaisys::utils::cast<float>(q_vec[dd]) * llaisys::utils::cast<float>(k_vec[dd]);
                    }
                    scores[kj] = dot * scale;
                }
                if (scores[kj] > max_score) {
                    max_score = scores[kj];
                }
            }

            // Compute softmax
            float sum_exp = 0.0f;
            for (size_t kj = 0; kj < kvlen; kj++) {
                scores[kj] = std::exp(scores[kj] - max_score);
                sum_exp += scores[kj];
            }
            for (size_t kj = 0; kj < kvlen; kj++) {
                scores[kj] /= sum_exp;
            }

            // Compute weighted sum of values
            T *out_vec = attn_val + (qi * nh + h) * d;
            for (size_t dd = 0; dd < d; dd++) {
                float val = 0.0f;
                for (size_t kj = 0; kj < kvlen; kj++) {
                    const T *v_vec = v + (kj * nkvh + kvh) * d;
                    val += scores[kj] * llaisys::utils::cast<float>(v_vec[dd]);
                }
                out_vec[dd] = llaisys::utils::cast<T>(val);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t dtype, float scale,
                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh, size_t d) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val),
                               reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k),
                               reinterpret_cast<const float *>(v),
                               scale, qlen, kvlen, nh, nkvh, d);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<fp16_t *>(attn_val),
                               reinterpret_cast<const fp16_t *>(q),
                               reinterpret_cast<const fp16_t *>(k),
                               reinterpret_cast<const fp16_t *>(v),
                               scale, qlen, kvlen, nh, nkvh, d);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<bf16_t *>(attn_val),
                               reinterpret_cast<const bf16_t *>(q),
                               reinterpret_cast<const bf16_t *>(k),
                               reinterpret_cast<const bf16_t *>(v),
                               scale, qlen, kvlen, nh, nkvh, d);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
