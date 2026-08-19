#include "rope_cpu.hpp"
#include "../../../utils.hpp"
#include <cmath>

template <typename T>
static void rope_(T *out, const T *in, const int64_t *pos_ids, float theta, size_t seqlen, size_t nhead, size_t d) {
    const size_t half_d = d / 2;

    for (size_t i = 0; i < seqlen; ++i) {
        int64_t p = pos_ids[i];
        for (size_t h = 0; h < nhead; ++h) {
            size_t base = (i * nhead + h) * d;
            for (size_t j = 0; j < half_d; ++j) {
                // exp(log(theta)*2j/d)
                float phi = static_cast<float>(p) / std::pow(theta, 2.0f * j / static_cast<float>(d));
                float cos_phi = std::cos(phi);
                float sin_phi = std::sin(phi);

                float a = llaisys::utils::cast<float>(in[base + j]);
                float b = llaisys::utils::cast<float>(in[base + half_d + j]);

                float a_out = a * cos_phi - b * sin_phi;
                float b_out = b * cos_phi + a * sin_phi;

                out[base + j] = llaisys::utils::cast<T>(a_out);
                out[base + half_d + j] = llaisys::utils::cast<T>(b_out);
            }
        }
    }
}

namespace llaisys::ops::cpu {
void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids, float theta, llaisysDataType_t type, size_t seqlen, size_t nhead, size_t d) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out),
                     reinterpret_cast<const float *>(in),
                     pos_ids, theta, seqlen, nhead, d);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out),
                     reinterpret_cast<const llaisys::bf16_t *>(in),
                     pos_ids, theta, seqlen, nhead, d);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out),
                     reinterpret_cast<const llaisys::fp16_t *>(in),
                     pos_ids, theta, seqlen, nhead, d);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
}