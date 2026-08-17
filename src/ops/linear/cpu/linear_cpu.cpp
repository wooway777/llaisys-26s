#include "linear_cpu.hpp"
#include "../../../utils.hpp"
#include <cstring>

// Y = xW^T + b
// x: [batch, in_dim], W: [out_dim, in_dim], b: [out_dim], Y: [batch, out_dim]
template <typename T>
void linear_(T *out, const T *in, const T *weight, const T *bias,
             size_t batch, size_t in_dim, size_t out_dim) {
    for (size_t i = 0; i < batch; i++) {
        const T *x_row = in + i * in_dim;
        T *y_row = out + i * out_dim;

        for (size_t j = 0; j < out_dim; j++) {
            const T *w_row = weight + j * in_dim; // j-th row of W

            float sum = 0.0f;
            for (size_t k = 0; k < in_dim; k++) {
                sum += llaisys::utils::cast<float>(x_row[k]) * llaisys::utils::cast<float>(w_row[k]);
            }

            if (bias) {
                sum += llaisys::utils::cast<float>(bias[j]);
            }

            y_row[j] = llaisys::utils::cast<T>(sum);
        }
    }
}

namespace llaisys::ops::cpu {
void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t dtype,
            size_t batch, size_t in_dim, size_t out_dim) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out),
                       reinterpret_cast<const float *>(in),
                       reinterpret_cast<const float *>(weight),
                       bias ? reinterpret_cast<const float *>(bias) : nullptr,
                       batch, in_dim, out_dim);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<fp16_t *>(out),
                       reinterpret_cast<const fp16_t *>(in),
                       reinterpret_cast<const fp16_t *>(weight),
                       bias ? reinterpret_cast<const fp16_t *>(bias) : nullptr,
                       batch, in_dim, out_dim);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<bf16_t *>(out),
                       reinterpret_cast<const bf16_t *>(in),
                       reinterpret_cast<const bf16_t *>(weight),
                       bias ? reinterpret_cast<const bf16_t *>(bias) : nullptr,
                       batch, in_dim, out_dim);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
