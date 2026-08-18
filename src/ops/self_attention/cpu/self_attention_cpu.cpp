#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <vector>

namespace llaisys::ops::cpu {

template <typename T>
void self_attention_(T *out, const T *q, const T *k, const T *v, float scale,
                     size_t qlen, size_t kvlen, size_t nh, size_t nkvh,
                     size_t dk, size_t dv) {
    ASSERT(nh % nkvh == 0, "SelfAttention: nh must be a multiple of nkvh.");
    size_t group = nh / nkvh;
    // Maximum number of valid keys can be up to kvlen.
    std::vector<float> scores(kvlen);

    for (size_t i = 0; i < qlen; i++) {
        // Last visible key index for this query (causal).
        ptrdiff_t last = static_cast<ptrdiff_t>(i) + static_cast<ptrdiff_t>(kvlen - qlen);
        for (size_t h = 0; h < nh; h++) {
            size_t hk = h / group;
            const T *qh = q + (i * nh + h) * dk;
            const T *kh_base = k + hk * dk;          // k[j, hk, :]
            const T *vh_base = v + hk * dv;          // v[j, hk, :]
            T *oh = out + (i * nh + h) * dv;

            // 1. Compute scaled scores for valid keys.
            float max_score = -INFINITY;
            size_t valid = 0;
            for (size_t j = 0; j < kvlen; j++) {
                if (static_cast<ptrdiff_t>(j) > last) {
                    break; // remaining keys are masked (causal)
                }
                const T *kj = kh_base + j * nkvh * dk;
                float dot = 0.f;
                for (size_t c = 0; c < dk; c++) {
                    dot += llaisys::utils::cast<float>(qh[c]) * llaisys::utils::cast<float>(kj[c]);
                }
                dot *= scale;
                scores[valid++] = dot;
                if (dot > max_score) {
                    max_score = dot;
                }
            }

            // 2. Softmax (numerically stable).
            float sum_exp = 0.f;
            for (size_t t = 0; t < valid; t++) {
                float e = std::exp(scores[t] - max_score);
                scores[t] = e;
                sum_exp += e;
            }
            float inv_sum = (sum_exp > 0.f) ? 1.f / sum_exp : 0.f;

            // 3. Weighted sum of values.
            for (size_t c = 0; c < dv; c++) {
                float acc = 0.f;
                for (size_t t = 0; t < valid; t++) {
                    size_t j = t; // valid keys are the first `valid` indices
                    const T *vj = vh_base + j * nkvh * dv;
                    acc += scores[t] * llaisys::utils::cast<float>(vj[c]);
                }
                oh[c] = llaisys::utils::cast<T>(acc * inv_sum);
            }
        }
    }
}

void self_attention(std::byte *out, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t type, float scale,
                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh,
                    size_t dk, size_t dv) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(out),
                               reinterpret_cast<const float *>(q),
                               reinterpret_cast<const float *>(k),
                               reinterpret_cast<const float *>(v), scale,
                               qlen, kvlen, nh, nkvh, dk, dv);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(out),
                               reinterpret_cast<const llaisys::bf16_t *>(q),
                               reinterpret_cast<const llaisys::bf16_t *>(k),
                               reinterpret_cast<const llaisys::bf16_t *>(v), scale,
                               qlen, kvlen, nh, nkvh, dk, dv);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(out),
                               reinterpret_cast<const llaisys::fp16_t *>(q),
                               reinterpret_cast<const llaisys::fp16_t *>(k),
                               reinterpret_cast<const llaisys::fp16_t *>(v), scale,
                               qlen, kvlen, nh, nkvh, dk, dv);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
