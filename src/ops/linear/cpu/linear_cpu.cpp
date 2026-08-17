#include "linear_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void linear_(T *out, const T *in, const T *weight, const T *bias,
             size_t rows, size_t in_features, size_t out_features) {
    for (size_t row = 0; row < rows; row++) {
        for (size_t out_col = 0; out_col < out_features; out_col++) {
            float sum = bias ? llaisys::utils::cast<float>(bias[out_col]) : 0.0f;
            for (size_t in_col = 0; in_col < in_features; in_col++) {
                sum += llaisys::utils::cast<float>(in[row * in_features + in_col])
                       * llaisys::utils::cast<float>(weight[out_col * in_features + in_col]);
            }
            out[row * out_features + out_col] = llaisys::utils::cast<T>(sum);
        }
    }
}

namespace llaisys::ops::cpu {
void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t dtype,
            size_t rows, size_t in_features, size_t out_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
                       reinterpret_cast<const fp16_t *>(weight), reinterpret_cast<const fp16_t *>(bias),
                       rows, in_features, out_features);
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                       reinterpret_cast<const float *>(weight), reinterpret_cast<const float *>(bias),
                       rows, in_features, out_features);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
                       reinterpret_cast<const bf16_t *>(weight), reinterpret_cast<const bf16_t *>(bias),
                       rows, in_features, out_features);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
