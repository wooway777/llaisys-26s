#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

// Rotary position embedding. Every head vector x = [a, b] (a, b in R^{d/2}) is
// rotated by phi = pos / theta^(2j/d):
//   a'_j = a_j * cos(phi) - b_j * sin(phi)
//   b'_j = b_j * cos(phi) + a_j * sin(phi)
template <typename T>
void rope_(T *out, const T *in, const int64_t *pos_ids, size_t seqlen, size_t nhead, size_t dim, float theta) {
    const size_t half = dim / 2;
    for (size_t s = 0; s < seqlen; s++) {
        const float pos = static_cast<float>(pos_ids[s]);
        for (size_t h = 0; h < nhead; h++) {
            const T *x = in + (s * nhead + h) * dim;
            T *y = out + (s * nhead + h) * dim;
            for (size_t j = 0; j < half; j++) {
                const float phi = pos / std::pow(theta, 2.0f * static_cast<float>(j) / static_cast<float>(dim));
                const float c = std::cos(phi);
                const float sn = std::sin(phi);
                const float a = llaisys::utils::cast<float>(x[j]);
                const float b = llaisys::utils::cast<float>(x[half + j]);
                y[j] = llaisys::utils::cast<T>(a * c - b * sn);
                y[half + j] = llaisys::utils::cast<T>(b * c + a * sn);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t dtype, size_t seqlen, size_t nhead, size_t dim, float theta) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids), seqlen, nhead, dim, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids), seqlen, nhead, dim, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in),
                     reinterpret_cast<const int64_t *>(pos_ids), seqlen, nhead, dim, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
