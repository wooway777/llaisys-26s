#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace {
template <typename T>
void rms_norm_(
    T *out,
    const T *in,
    const T *weight,
    size_t rows,
    size_t hidden,
    float eps) {
    for (size_t r = 0; r < rows; ++r) {
        size_t base = r * hidden;

        float sum_square = 0.0f;

        for (size_t j = 0; j < hidden; ++j) {
            float x = llaisys::utils::cast<float>(in[base + j]);
            sum_square += x * x;
        }

        float mean_square = sum_square / static_cast<float>(hidden);
        float scale = 1.0f / std::sqrt(mean_square + eps);

        for (size_t j = 0; j < hidden; ++j) {
            float x = llaisys::utils::cast<float>(in[base + j]);
            float w = llaisys::utils::cast<float>(weight[j]);
            float y = x * scale * w;

            out[base + j] = llaisys::utils::cast<T>(y);
        }
    }
}
} // namespace

namespace llaisys::ops::cpu {
void rms_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t rows,
    size_t hidden,
    float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            rows,
            hidden,
            eps);

    case LLAISYS_DTYPE_F16:
        return rms_norm_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            rows,
            hidden,
            eps);

    case LLAISYS_DTYPE_BF16:
        return rms_norm_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            rows,
            hidden,
            eps);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu