#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

// RoPE: Rotary Position Embedding
// in: [seqlen, nhead, d], pos_ids: [seqlen] (int64)
// Split each head vector into [a, b] where a, b are first/second half
// a'_j = a_j * cos(phi_j) - b_j * sin(phi_j)
// b'_j = b_j * cos(phi_j) + a_j * sin(phi_j)
// phi_j = pos_id / theta^(2j/d)
template <typename T>
void rope_(T *out, const T *in, const int64_t *pos_ids,
           float theta, size_t seqlen, size_t nhead, size_t d) {
    size_t half_d = d / 2;

    for (size_t s = 0; s < seqlen; s++) {
        int64_t pos = pos_ids[s];
        float pos_f = static_cast<float>(pos);

        for (size_t h = 0; h < nhead; h++) {
            const T *x = in + (s * nhead + h) * d;
            T *y = out + (s * nhead + h) * d;

            for (size_t j = 0; j < half_d; j++) {
                // Compute angle phi = pos / theta^(2j/d)
                float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(d);
                float freq = pos_f / std::pow(theta, exponent);
                float cos_freq = std::cos(freq);
                float sin_freq = std::sin(freq);

                float a = llaisys::utils::cast<float>(x[j]);
                float b = llaisys::utils::cast<float>(x[j + half_d]);

                y[j] = llaisys::utils::cast<T>(a * cos_freq - b * sin_freq);
                y[j + half_d] = llaisys::utils::cast<T>(b * cos_freq + a * sin_freq);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t dtype, llaisysDataType_t pos_dtype,
          float theta, size_t seqlen, size_t nhead, size_t d) {
    const auto *pos_ptr = reinterpret_cast<const int64_t *>(pos_ids);

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out),
                     reinterpret_cast<const float *>(in),
                     pos_ptr, theta, seqlen, nhead, d);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<fp16_t *>(out),
                     reinterpret_cast<const fp16_t *>(in),
                     pos_ptr, theta, seqlen, nhead, d);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<bf16_t *>(out),
                     reinterpret_cast<const bf16_t *>(in),
                     pos_ptr, theta, seqlen, nhead, d);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
