#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rms_norm_(
    T *out,
    const T *in,
    const T *weight,
    size_t rows,
    size_t hidden_size,
    float eps) {
    for (size_t row = 0; row < rows; ++row) {
        const size_t row_offset = row * hidden_size;

        float sum_sq = 0.0f;

        for (size_t col = 0; col < hidden_size; ++col) {
            const float x = llaisys::utils::cast<float>(in[row_offset + col]);

            sum_sq += x * x;
        }

        const float mean_sq = sum_sq / llaisys::utils::cast<float>(hidden_size);

        const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);

        for (size_t col = 0; col < hidden_size; ++col) {
            const float x = llaisys::utils::cast<float>(in[row_offset + col]);
            const float w = llaisys::utils::cast<float>(weight[col]);

            out[row_offset + col] = llaisys::utils::cast<T>(x * inv_rms * w);
        }
    }
}

namespace llaisys::ops::cpu {

void rms_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t rows,
    size_t hidden_size,
    float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            rows,
            hidden_size,
            eps);

    case LLAISYS_DTYPE_F16:
        return rms_norm_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            rows,
            hidden_size,
            eps);

    case LLAISYS_DTYPE_BF16:
        return rms_norm_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            rows,
            hidden_size,
            eps);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu