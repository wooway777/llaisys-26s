#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

// Y_i = W_i * X_i / sqrt(mean(X^2) + eps), row-wise.
// Accumulate in float for numerical stability with f16/bf16.
template <typename T>
void rms_norm_(T *out, const T *in, const T *weight, size_t num_rows, size_t dim, float eps) {
    for (size_t r = 0; r < num_rows; r++) {
        const T *x = in + r * dim;
        T *y = out + r * dim;
        float ss = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            const float v = llaisys::utils::cast<float>(x[j]);
            ss += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
        for (size_t j = 0; j < dim; j++) {
            y[j] = llaisys::utils::cast<T>(
                llaisys::utils::cast<float>(weight[j]) * llaisys::utils::cast<float>(x[j]) * inv_rms);
        }
    }
}

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t dtype, size_t num_rows, size_t dim, float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight), num_rows, dim, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in),
                         reinterpret_cast<const llaisys::fp16_t *>(weight), num_rows, dim, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in),
                         reinterpret_cast<const llaisys::bf16_t *>(weight), num_rows, dim, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
