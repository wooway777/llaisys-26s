#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace llaisys::ops::cpu {

template <typename T>
void rms_norm_(T *out, const T *in, const T *weight, size_t rows, size_t d, float eps) {
    for (size_t r = 0; r < rows; r++) {
        const T *x = in + r * d;
        T *y = out + r * d;
        float sum_sq = 0.f;
        for (size_t i = 0; i < d; i++) {
            float v = llaisys::utils::cast<float>(x[i]);
            sum_sq += v * v;
        }
        float mean_sq = sum_sq / static_cast<float>(d);
        float inv = 1.f / std::sqrt(mean_sq + eps);
        for (size_t i = 0; i < d; i++) {
            float v = llaisys::utils::cast<float>(x[i]);
            float w = llaisys::utils::cast<float>(weight[i]);
            y[i] = llaisys::utils::cast<T>(v * inv * w);
        }
    }
}

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t type, size_t rows, size_t d, float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out),
                         reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight), rows, d, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out),
                         reinterpret_cast<const llaisys::bf16_t *>(in),
                         reinterpret_cast<const llaisys::bf16_t *>(weight), rows, d, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out),
                         reinterpret_cast<const llaisys::fp16_t *>(in),
                         reinterpret_cast<const llaisys::fp16_t *>(weight), rows, d, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
