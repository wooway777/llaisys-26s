#include "self_attention_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
template <typename T>
void self_attention_(
    T *attn_val,
    const T *q,
    const T *k,
    const T *v,
    size_t qlen,
    size_t kvlen,
    size_t nh,
    size_t nkvh,
    size_t hd,
    float scale) {
    size_t group = nh / nkvh;
    std::vector<float> scores(kvlen);

    for (size_t qi = 0; qi < qlen; ++qi) {
        size_t visible_end = kvlen - qlen + qi;

        for (size_t qh = 0; qh < nh; ++qh) {
            size_t kvh = qh / group;

            float max_score = -std::numeric_limits<float>::infinity();

            for (size_t ki = 0; ki < kvlen; ++ki) {
                if (ki > visible_end) {
                    scores[ki] = -std::numeric_limits<float>::infinity();
                    continue;
                }

                float dot = 0.0f;

                for (size_t d = 0; d < hd; ++d) {
                    float qv = llaisys::utils::cast<float>(
                        q[(qi * nh + qh) * hd + d]);
                    float kv = llaisys::utils::cast<float>(
                        k[(ki * nkvh + kvh) * hd + d]);
                    dot += qv * kv;
                }

                scores[ki] = dot * scale;
                max_score = std::max(max_score, scores[ki]);
            }

            float denom = 0.0f;

            for (size_t ki = 0; ki < kvlen; ++ki) {
                if (ki > visible_end) {
                    continue;
                }

                scores[ki] = std::exp(scores[ki] - max_score);
                denom += scores[ki];
            }

            for (size_t d = 0; d < hd; ++d) {
                float acc = 0.0f;

                for (size_t ki = 0; ki < kvlen; ++ki) {
                    if (ki > visible_end) {
                        continue;
                    }

                    float prob = scores[ki] / denom;
                    float vv = llaisys::utils::cast<float>(
                        v[(ki * nkvh + kvh) * hd + d]);
                    acc += prob * vv;
                }

                attn_val[(qi * nh + qh) * hd + d] =
                    llaisys::utils::cast<T>(acc);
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
    size_t qlen,
    size_t kvlen,
    size_t nh,
    size_t nkvh,
    size_t hd,
    float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(
            reinterpret_cast<float *>(attn_val),
            reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k),
            reinterpret_cast<const float *>(v),
            qlen,
            kvlen,
            nh,
            nkvh,
            hd,
            scale);

    case LLAISYS_DTYPE_F16:
        return self_attention_(
            reinterpret_cast<llaisys::fp16_t *>(attn_val),
            reinterpret_cast<const llaisys::fp16_t *>(q),
            reinterpret_cast<const llaisys::fp16_t *>(k),
            reinterpret_cast<const llaisys::fp16_t *>(v),
            qlen,
            kvlen,
            nh,
            nkvh,
            hd,
            scale);

    case LLAISYS_DTYPE_BF16:
        return self_attention_(
            reinterpret_cast<llaisys::bf16_t *>(attn_val),
            reinterpret_cast<const llaisys::bf16_t *>(q),
            reinterpret_cast<const llaisys::bf16_t *>(k),
            reinterpret_cast<const llaisys::bf16_t *>(v),
            qlen,
            kvlen,
            nh,
            nkvh,
            hd,
            scale);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu