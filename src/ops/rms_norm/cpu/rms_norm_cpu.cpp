#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void rms_norm_(T *out, const T *in, const T *weight, const float eps, size_t in_dim, size_t hidden_dim) {
    double *res = new double[hidden_dim];
    for (size_t i = 0; i < in_dim; i++) {
        double rms = 0;
        for (size_t j = 0; j < hidden_dim; j++) {
            rms += std::pow(llaisys::utils::cast<float>(in[i * hidden_dim + j]), 2);
            res[j] = llaisys::utils::cast<float>(weight[j]) * llaisys::utils::cast<float>(in[i * hidden_dim + j]);
        }
        rms = std::sqrt(rms / (float)hidden_dim + eps);
        for (size_t j = 0; j < hidden_dim; j++) {
            out[i * hidden_dim + j] = llaisys::utils::cast<T>(res[j] / rms);
        }
    }
    delete[] res;
}

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out, std::byte *in, std::byte *weight, float eps, llaisysDataType_t type, size_t in_dim, size_t hidden_dim) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), eps, in_dim, hidden_dim);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), reinterpret_cast<const llaisys::bf16_t *>(weight), eps, in_dim, hidden_dim);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), reinterpret_cast<const llaisys::fp16_t *>(weight), eps, in_dim, hidden_dim);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
