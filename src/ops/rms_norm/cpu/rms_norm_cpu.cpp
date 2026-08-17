#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace llaisys::ops::cpu {
template <typename T>
static void rms_norm_(T *out, const T *in, const T *weight, size_t rows, size_t hidden_size, float eps) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (ptrdiff_t row = 0; row < static_cast<ptrdiff_t>(rows); ++row) {
        const size_t offset = static_cast<size_t>(row) * hidden_size;
        float square_sum = 0.0f;
        for (size_t col = 0; col < hidden_size; ++col) {
            const float value = utils::cast<float>(in[offset + col]);
            square_sum += value * value;
        }
        const float inverse_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(hidden_size) + eps);
        for (size_t col = 0; col < hidden_size; ++col) {
            const float value = utils::cast<float>(in[offset + col]);
            const float scale = utils::cast<float>(weight[col]);
            out[offset + col] = utils::cast<T>(value * inverse_rms * scale);
        }
    }
}

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t dtype, size_t rows, size_t hidden_size, float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight), rows, hidden_size, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
                         reinterpret_cast<const fp16_t *>(weight), rows, hidden_size, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
                         reinterpret_cast<const bf16_t *>(weight), rows, hidden_size, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
