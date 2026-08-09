#include "linear_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void linear_(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t rows,
    size_t in_features,
    size_t out_features) {
    for (size_t row = 0; row < rows; ++row) {
        for (size_t out_feature = 0; out_feature < out_features; ++out_feature) {
            float accumulator = 0.0f;

            if (bias != nullptr) {
                accumulator = llaisys::utils::cast<float>(bias[out_feature]);
            }

            for (size_t in_feature = 0; in_feature < in_features; ++in_feature) {
                const size_t in_offset = row * in_features + in_feature;
                const size_t weight_offset = out_feature * in_features + in_feature;

                const float input_value = llaisys::utils::cast<float>(in[in_offset]);
                const float weight_value = llaisys::utils::cast<float>(weight[weight_offset]);

                accumulator += input_value * weight_value;
            }

            const size_t out_offset = row * out_features + out_feature;

            out[out_offset] = llaisys::utils::cast<T>(accumulator);
        }
    }
}

namespace llaisys::ops::cpu {

void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t rows,
    size_t in_features,
    size_t out_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            bias == nullptr
                ? nullptr
                : reinterpret_cast<const float *>(bias),
            rows,
            in_features,
            out_features);

    case LLAISYS_DTYPE_F16:
        return linear_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            bias == nullptr
                ? nullptr
                : reinterpret_cast<const llaisys::fp16_t *>(bias),
            rows,
            in_features,
            out_features);

    case LLAISYS_DTYPE_BF16:
        return linear_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            bias == nullptr
                ? nullptr
                : reinterpret_cast<const llaisys::bf16_t *>(bias),
            rows,
            in_features,
            out_features);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu