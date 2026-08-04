#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

// Y_i = W_i * X_i / sqrt(mean(X_j^2) + eps)
// Normalization along the last dimension
template <typename T>
void rms_norm_(T *out, const T *in, const T *weight,
               float eps, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; i++) {
        const T *x_row = in + i * cols;
        T *y_row = out + i * cols;

        // Compute sum of squares
        float sum_sq = 0.0f;
        for (size_t j = 0; j < cols; j++) {
            float val = llaisys::utils::cast<float>(x_row[j]);
            sum_sq += val * val;
        }

        // Compute RMS norm
        float mean_sq = sum_sq / static_cast<float>(cols);
        float rms_inv = 1.0f / std::sqrt(mean_sq + eps);

        // Apply normalization with weight
        for (size_t j = 0; j < cols; j++) {
            float val = llaisys::utils::cast<float>(x_row[j]);
            float w = llaisys::utils::cast<float>(weight[j]);
            y_row[j] = llaisys::utils::cast<T>(w * val * rms_inv);
        }
    }
}

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t dtype, float eps, size_t rows, size_t cols) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out),
                         reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight),
                         eps, rows, cols);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<fp16_t *>(out),
                         reinterpret_cast<const fp16_t *>(in),
                         reinterpret_cast<const fp16_t *>(weight),
                         eps, rows, cols);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<bf16_t *>(out),
                         reinterpret_cast<const bf16_t *>(in),
                         reinterpret_cast<const bf16_t *>(weight),
                         eps, rows, cols);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
