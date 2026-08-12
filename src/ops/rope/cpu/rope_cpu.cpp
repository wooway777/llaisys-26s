#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rope_(T *out, const T *in, const int64_t *pos_ids,
           size_t seqlen, size_t nhead, size_t hd, float theta) {
    size_t half_hd = hd / 2;

    for (size_t s = 0; s < seqlen; s++) {
        int64_t pos = pos_ids[s];
        for (size_t h = 0; h < nhead; h++) {
            for (size_t j = 0; j < half_hd; j++) {
                // Compute angle: phi = pos / theta^(2j/d)
                float freq = static_cast<float>(pos) / std::pow(theta, 2.0f * static_cast<float>(j) / static_cast<float>(hd));
                float cos_val = std::cos(freq);
                float sin_val = std::sin(freq);

                size_t idx_a = s * nhead * hd + h * hd + j;
                size_t idx_b = s * nhead * hd + h * hd + j + half_hd;

                float a = llaisys::utils::cast<float>(in[idx_a]);
                float b = llaisys::utils::cast<float>(in[idx_b]);

                float a_prime = a * cos_val - b * sin_val;
                float b_prime = b * cos_val + a * sin_val;

                out[idx_a] = llaisys::utils::cast<T>(a_prime);
                out[idx_b] = llaisys::utils::cast<T>(b_prime);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t type, size_t seqlen, size_t nhead, size_t hd, float theta) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out),
                     reinterpret_cast<const float *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids),
                     seqlen, nhead, hd, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out),
                     reinterpret_cast<const llaisys::bf16_t *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids),
                     seqlen, nhead, hd, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out),
                     reinterpret_cast<const llaisys::fp16_t *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids),
                     seqlen, nhead, hd, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
