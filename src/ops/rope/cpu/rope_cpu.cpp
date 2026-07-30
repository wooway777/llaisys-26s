#include "rope_cpu.hpp"
#include <cmath>
#include "../../../utils.hpp"

template <typename T>
void rope_(T *out,const T *in,const int64_t *pos_ids,size_t seq_len,
    size_t num_heads,size_t head_dim,float theta) {
        size_t half = head_dim >> 1;
        for(size_t k = 0;k < seq_len;k++)
        {
            int64_t pos_id = pos_ids[k];
            for(size_t i = 0;i < num_heads;i++)
            {
                for(size_t j = 0;j < half;j++)
                {
                    float angle = static_cast<float>(pos_id) / 
                    std::pow(theta, 2.0f * j / head_dim);

                    float cos_angle = std::cos(angle);
                    float sin_angle = std::sin(angle);

                    size_t idx = k * num_heads * head_dim + i * head_dim + j;
                    T ans_out1 = llaisys::utils::cast<T>
                    (llaisys::utils::cast<float>(in[idx]) * cos_angle - 
                    llaisys::utils::cast<float>(in[idx + half]) * sin_angle);

                    T ans_out2 = llaisys::utils::cast<T>
                    (llaisys::utils::cast<float>(in[idx]) * sin_angle +
                    llaisys::utils::cast<float>(in[idx + half]) * cos_angle);

                    out[idx] = ans_out1;
                    out[idx + half] = ans_out2;
                }
            }
        }
            
    
}

namespace llaisys::ops::cpu {
void rope(std::byte *out,
          const std::byte *in,
          const std::byte *pos_ids,
          llaisysDataType_t type,
          size_t seq_len,
          size_t num_heads,
          size_t head_dim,
          float theta) {
    const auto *positions = reinterpret_cast<const int64_t *>(pos_ids);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out),
                     reinterpret_cast<const float *>(in),
                     positions,seq_len,
                     num_heads,
                     head_dim,
                     theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out),
                     reinterpret_cast<const llaisys::bf16_t *>(in),
                     positions,
                     seq_len,
                     num_heads,
                     head_dim,
                     theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out),
                     reinterpret_cast<const llaisys::fp16_t *>(in),
                     positions,
                     seq_len,
                     num_heads,
                     head_dim,
                     theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
