#include "rope_cpu.hpp"
#include "../../../utils.hpp"
#include <cmath>
#include <cstdint>

template<typename T>
void rope_(T *out, const T *input, const int64_t *pos_ids, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
   size_t half_dim = head_dim / 2;
   for(size_t seq=0; seq<seq_len; ++seq) {
       float pos_id = static_cast<float>(pos_ids[seq]);
       for(size_t j=0; j<half_dim; ++j){
        float exponent = 2.0f * static_cast<float>(j) / static_cast<float>(head_dim);
        float angle = pos_id / std::pow(theta, exponent);
        float cos_angle = std::cos(angle);
        float sin_angle = std::sin(angle);
        for(size_t head=0; head<n_heads; ++head) {
            size_t idx = seq * n_heads * head_dim + head * head_dim + j;
            float a = llaisys::utils::cast<float>(input[idx]);
            float b = llaisys::utils::cast<float>(input[idx + half_dim]);
            float a_out = a * cos_angle - b * sin_angle;
            float b_out = a * sin_angle + b * cos_angle;
            out[idx] = llaisys::utils::cast<T>(a_out);
            out[idx + half_dim] = llaisys::utils::cast<T>(b_out);
   }
}
}
}
namespace llaisys::ops::cpu {
    void rope(std::byte *out, const std::byte *input, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
        switch (type) {
        case LLAISYS_DTYPE_F32:
            return rope_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(input),
                         reinterpret_cast<const int64_t *>(pos_ids), seq_len, n_heads, head_dim, theta);
        case LLAISYS_DTYPE_BF16:
            return rope_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(input),
                         reinterpret_cast<const int64_t *>(pos_ids), seq_len, n_heads, head_dim, theta);
        case LLAISYS_DTYPE_F16:
            return rope_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(input),
                         reinterpret_cast<const int64_t *>(pos_ids), seq_len, n_heads, head_dim, theta);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }
}