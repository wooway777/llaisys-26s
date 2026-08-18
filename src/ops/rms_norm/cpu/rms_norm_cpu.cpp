#include "rms_norm_cpu.hpp"
#include <cmath>
#include "../../../utils.hpp"

template <typename T>
void rms_norm_(T *out, const T *in, const T *weight, size_t num_rows, size_t hidden_size, float eps) {
    
    float inv_hidden_size = 1.0f / static_cast<float>(hidden_size);
    for (size_t i = 0; i < num_rows; i++) {
        float sum_squares = 0.0f;
        for (size_t j = 0; j < hidden_size; j++) {
            float val = llaisys::utils::cast<float>(in[i * hidden_size + j]);
            sum_squares += val * val;
        }
        float rms = std::sqrt(sum_squares * inv_hidden_size + eps);
        for (size_t j = 0; j < hidden_size; j++) {
            out[i * hidden_size + j] = llaisys::utils::cast<T>
            (llaisys::utils::cast<float>(in[i * hidden_size + j]) / rms * 
            llaisys::utils::cast<float>(weight[j]));
        }
    }
}

namespace llaisys::ops::cpu {
void rms_norm(std::byte *out,
              const std::byte *in,
              const std::byte *weight,
              llaisysDataType_t type,
              size_t num_rows,
              size_t hidden_size,
              float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out),
                         reinterpret_cast<const float *>(in),
                         reinterpret_cast<const float *>(weight),
                         num_rows,
                         hidden_size,
                         eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out),
                         reinterpret_cast<const llaisys::bf16_t *>(in),
                         reinterpret_cast<const llaisys::bf16_t *>(weight),
                         num_rows,
                         hidden_size,
                         eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out),
                         reinterpret_cast<const llaisys::fp16_t *>(in),
                         reinterpret_cast<const llaisys::fp16_t *>(weight),
                         num_rows,
                         hidden_size,
                         eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
