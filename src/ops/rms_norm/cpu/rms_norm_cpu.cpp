#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <type_traits>

namespace {

template <typename T>
float as_float(T value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<float>(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
T from_float(float value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<T>(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
void rms_norm_(
    T *out,
    const T *in,
    const T *weight,
    size_t rows,
    size_t row_length,
    float eps) {
    for (size_t row = 0; row < rows; ++row) {
        const T *input_row = in + row * row_length;
        T *output_row = out + row * row_length;

        float sum_of_squares = 0.0f;
        for (size_t col = 0; col < row_length; ++col) {
            const float value = as_float(input_row[col]);
            sum_of_squares += value * value;
        }

        const float mean_square = sum_of_squares / static_cast<float>(row_length);
        const float inverse_rms = 1.0f / std::sqrt(mean_square + eps);

        for (size_t col = 0; col < row_length; ++col) {
            const float normalized =
                as_float(input_row[col]) * inverse_rms * as_float(weight[col]);
            output_row[col] = from_float<T>(normalized);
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
    size_t row_length,
    float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            rows,
            row_length,
            eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(
            reinterpret_cast<fp16_t *>(out),
            reinterpret_cast<const fp16_t *>(in),
            reinterpret_cast<const fp16_t *>(weight),
            rows,
            row_length,
            eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(
            reinterpret_cast<bf16_t *>(out),
            reinterpret_cast<const bf16_t *>(in),
            reinterpret_cast<const bf16_t *>(weight),
            rows,
            row_length,
            eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
