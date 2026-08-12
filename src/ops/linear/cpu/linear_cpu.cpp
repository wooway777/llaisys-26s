#include "linear_cpu.hpp"

#include "../../../utils.hpp"

namespace {
template <typename T>
void linear_(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t m,
    size_t in_features,
    size_t out_features) {
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < out_features; ++col) {
            float acc = 0.0f;

            for (size_t k = 0; k < in_features; ++k) {
                float x = llaisys::utils::cast<float>(in[row * in_features + k]);
                float w = llaisys::utils::cast<float>(weight[col * in_features + k]);
                acc += x * w;
            }

            if (bias != nullptr) {
                acc += llaisys::utils::cast<float>(bias[col]);
            }

            out[row * out_features + col] = llaisys::utils::cast<T>(acc);
        }
    }
}
} // namespace

namespace llaisys::ops::cpu {
void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t m,
    size_t in_features,
    size_t out_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            m,
            in_features,
            out_features);

    case LLAISYS_DTYPE_F16:
        return linear_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias),
            m,
            in_features,
            out_features);

    case LLAISYS_DTYPE_BF16:
        return linear_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias),
            m,
            in_features,
            out_features);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu