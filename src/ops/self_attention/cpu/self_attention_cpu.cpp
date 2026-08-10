#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <vector>

// Causal self-attention with GQA support:
//   A = Q K^T * scale, Y = causal_softmax(A) V
// q: [qlen, nhead, d], k/v: [kvlen, nkvhead, d], attn_val: [qlen, nhead, d].
// Query i holds global position (kvlen - qlen + i) and may attend to keys
// [0, kvlen - qlen + i]. Scores and softmax are computed in float.
template <typename T>
void self_attention_(T *attn_val, const T *q, const T *k, const T *v,
                     size_t qlen, size_t kvlen, size_t nhead, size_t nkvhead, size_t dim, float scale) {
    const size_t group = nhead / nkvhead; // query heads per kv head
    std::vector<float> scores(kvlen);

    for (size_t h = 0; h < nhead; h++) {
        const size_t kvh = h / group;
        for (size_t i = 0; i < qlen; i++) {
            const size_t allowed = kvlen - qlen + i; // last visible key index
            const T *qi = q + (i * nhead + h) * dim;

            // scaled dot-product scores against all visible keys
            float max_score = -INFINITY;
            for (size_t t = 0; t <= allowed; t++) {
                const T *kt = k + (t * nkvhead + kvh) * dim;
                float s = 0.0f;
                for (size_t j = 0; j < dim; j++) {
                    s += llaisys::utils::cast<float>(qi[j]) * llaisys::utils::cast<float>(kt[j]);
                }
                s *= scale;
                scores[t] = s;
                if (s > max_score) {
                    max_score = s;
                }
            }

            // numerically stable softmax
            float sum = 0.0f;
            for (size_t t = 0; t <= allowed; t++) {
                scores[t] = std::exp(scores[t] - max_score);
                sum += scores[t];
            }
            const float inv_sum = 1.0f / sum;

            // weighted sum of values
            T *y = attn_val + (i * nhead + h) * dim;
            for (size_t j = 0; j < dim; j++) {
                float acc = 0.0f;
                for (size_t t = 0; t <= allowed; t++) {
                    acc += scores[t] * inv_sum * llaisys::utils::cast<float>(v[(t * nkvhead + kvh) * dim + j]);
                }
                y[j] = llaisys::utils::cast<T>(acc);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, const std::byte *q, const std::byte *k, const std::byte *v,
                    llaisysDataType_t dtype, size_t qlen, size_t kvlen, size_t nhead, size_t nkvhead,
                    size_t dim, float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val), reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
                               qlen, kvlen, nhead, nkvhead, dim, scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val), reinterpret_cast<const llaisys::fp16_t *>(q),
                               reinterpret_cast<const llaisys::fp16_t *>(k), reinterpret_cast<const llaisys::fp16_t *>(v),
                               qlen, kvlen, nhead, nkvhead, dim, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val), reinterpret_cast<const llaisys::bf16_t *>(q),
                               reinterpret_cast<const llaisys::bf16_t *>(k), reinterpret_cast<const llaisys::bf16_t *>(v),
                               qlen, kvlen, nhead, nkvhead, dim, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
