#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace {

template <typename T>
void rms_norm_(T *out,
               const T *in,
               const T *weight,
               size_t rows,
               size_t columns,
               float eps) {
    for (size_t row = 0; row < rows; ++row) {
        float square_sum = 0.0f;
        const size_t row_offset = row * columns;
        for (size_t column = 0; column < columns; ++column) {
            const float value =
                llaisys::utils::cast<float>(in[row_offset + column]);
            square_sum += value * value;
        }

        const float inverse_rms =
            1.0f / std::sqrt(square_sum / static_cast<float>(columns) + eps);
        for (size_t column = 0; column < columns; ++column) {
            const float value =
                llaisys::utils::cast<float>(in[row_offset + column]);
            const float scale = llaisys::utils::cast<float>(weight[column]);
            out[row_offset + column] =
                llaisys::utils::cast<T>(value * inverse_rms * scale);
        }
    }
}

} // namespace

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out,
              const std::byte *in,
              const std::byte *weight,
              llaisysDataType_t dtype,
              size_t rows,
              size_t columns,
              float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out),
                         reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight),
                         rows, columns, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<fp16_t *>(out),
                         reinterpret_cast<const fp16_t *>(in),
                         reinterpret_cast<const fp16_t *>(weight),
                         rows, columns, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<bf16_t *>(out),
                         reinterpret_cast<const bf16_t *>(in),
                         reinterpret_cast<const bf16_t *>(weight),
                         rows, columns, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
