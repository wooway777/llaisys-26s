#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rms_norm_(T *out, const T *in, const T *weight, size_t rows, size_t hidden, float eps) {
    for (size_t i = 0; i < rows; i++) {
        float sumsq = 0.0f;
        for (size_t j = 0; j < hidden; j++) {
            float v = llaisys::utils::cast<float>(in[i * hidden + j]);
            sumsq += v * v;
        }
        float scale = 1.0f / std::sqrt(sumsq / static_cast<float>(hidden) + eps);
        for (size_t j = 0; j < hidden; j++) {
            float v = llaisys::utils::cast<float>(in[i * hidden + j]) * scale
                      * llaisys::utils::cast<float>(weight[j]);
            out[i * hidden + j] = llaisys::utils::cast<T>(v);
        }
    }
}

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type,
              size_t rows, size_t hidden, float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight), rows, hidden, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in),
                         reinterpret_cast<const llaisys::bf16_t *>(weight), rows, hidden, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in),
                         reinterpret_cast<const llaisys::fp16_t *>(weight), rows, hidden, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
