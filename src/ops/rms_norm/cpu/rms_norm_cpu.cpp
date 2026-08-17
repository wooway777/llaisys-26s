#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rms_norm_(T *out, const T *in, const T *weight,
               size_t rows, size_t width, float eps) {
    for (size_t row = 0; row < rows; row++) {
        const T *input_row = in + row * width;
        T *output_row = out + row * width;
        float mean_square = 0.0f;
        for (size_t col = 0; col < width; col++) {
            const float value = llaisys::utils::cast<float>(input_row[col]);
            // Match the reference test's dtype-preserving pow/mean/rsqrt/mul chain.
            const T squared = llaisys::utils::cast<T>(value * value);
            mean_square += llaisys::utils::cast<float>(squared);
        }
        const T mean = llaisys::utils::cast<T>(mean_square / static_cast<float>(width));
        const T adjusted_mean = llaisys::utils::cast<T>(llaisys::utils::cast<float>(mean) + eps);
        const T inv_rms = llaisys::utils::cast<T>(1.0f / std::sqrt(llaisys::utils::cast<float>(adjusted_mean)));
        for (size_t col = 0; col < width; col++) {
            const float value = llaisys::utils::cast<float>(input_row[col]);
            const T normalized = llaisys::utils::cast<T>(value * llaisys::utils::cast<float>(inv_rms));
            output_row[col] = llaisys::utils::cast<T>(llaisys::utils::cast<float>(normalized)
                                                      * llaisys::utils::cast<float>(weight[col]));
        }
    }
}

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t dtype, size_t rows, size_t width, float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
                         reinterpret_cast<const fp16_t *>(weight), rows, width, eps);
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight), rows, width, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
                         reinterpret_cast<const bf16_t *>(weight), rows, width, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
