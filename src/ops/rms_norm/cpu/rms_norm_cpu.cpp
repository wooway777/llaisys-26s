#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rms_norm_(
    T *out,
    const T *in,
    const T *weight,
    size_t rows,
    size_t row_size,
    float eps) {

#pragma omp parallel for
    for (int64_t row = 0; row < static_cast<int64_t>(rows); ++row) {
        const T *in_row = in + static_cast<size_t>(row) * row_size;
        T *out_row = out + static_cast<size_t>(row) * row_size;
        float square_sum = 0.0f;

        for (size_t col = 0; col < row_size; ++col) {
            const float value = llaisys::utils::cast<float>(in_row[col]);
            square_sum += value * value;
        }

        const float inv_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(row_size) + eps);

        for (size_t col = 0; col < row_size; ++col) {
            const float value = llaisys::utils::cast<float>(in_row[col]);
            const float scale = llaisys::utils::cast<float>(weight[col]);
            out_row[col] = llaisys::utils::cast<T>(value * inv_rms * scale);
        }
    }
}

namespace llaisys::ops::cpu {
void rms_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    llaisysDataType_t type,
    size_t rows,
    size_t row_size,
    float eps) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            rows,
            row_size,
            eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            rows,
            row_size,
            eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            rows,
            row_size,
            eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
