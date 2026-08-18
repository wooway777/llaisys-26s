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
        const T *input_row = in + row * hidden_size;
        T *output_row = out + row * hidden_size;

        float sum_of_squares = 0.0f;
        for (size_t col = 0; col < hidden_size; ++col) {
            const float value = llaisys::utils::cast<float>(input_row[col]);
            sum_of_squares += value * value;
        }

        const float inv_rms = 1.0f / std::sqrt(sum_of_squares / hidden_size + eps);

        for (size_t col = 0; col < hidden_size; ++col) {
            const float value = llaisys::utils::cast<float>(input_row[col]);
            const float scale = llaisys::utils::cast<float>(weight[col]);
            output_row[col] = llaisys::utils::cast<T>(value * inv_rms * scale);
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