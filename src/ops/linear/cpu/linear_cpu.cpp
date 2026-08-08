#include "linear_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void linear_(T *out, const T *in, const T *weight, const T *bias, size_t in_dim, size_t hidden_dim, size_t out_dim) {
    for (size_t i = 0; i < in_dim; i++) {
        for (size_t j = 0; j < out_dim; j++) {
            float current = llaisys::utils::cast<float>(bias[j]);
            for (size_t k = 0; k < hidden_dim; k++) {
                current += llaisys::utils::cast<float>(in[i * hidden_dim + k]) * llaisys::utils::cast<float>(weight[j * hidden_dim + k]);
            }
            out[i * out_dim + j] = llaisys::utils::cast<T>(current);
        }
    }
}

namespace llaisys::ops::cpu {
void linear(std::byte *out, std::byte *in, std::byte *weight, std::byte *bias, llaisysDataType_t type, size_t in_dim, size_t hidden_dim, size_t out_dim) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), reinterpret_cast<const float *>(bias), in_dim, hidden_dim, out_dim);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), reinterpret_cast<const llaisys::bf16_t *>(weight), reinterpret_cast<const llaisys::bf16_t *>(bias), in_dim, hidden_dim, out_dim);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), reinterpret_cast<const llaisys::fp16_t *>(weight), reinterpret_cast<const llaisys::fp16_t *>(bias), in_dim, hidden_dim, out_dim);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
