#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>


template <typename T>
void embedding_(T *out,int64_t *index, const T *weight, size_t size, size_t weight_size) {
    for (size_t i = 0; i < size; i++)
    {
        for(size_t j = 0; j < weight_size; j++)
        {
            out[i * weight_size + j] = weight[index[i] * weight_size + j];
        }
        
    }
    
}

namespace llaisys::ops::cpu {
void embedding(std::byte *out, std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t size, size_t weight_size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return embedding_(reinterpret_cast<float *>(out), reinterpret_cast<int64_t *>(index), reinterpret_cast<const float *>(weight), size, weight_size);
    case LLAISYS_DTYPE_BF16:
        return embedding_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<int64_t *>(index), reinterpret_cast<const llaisys::bf16_t *>(weight), size, weight_size);
    case LLAISYS_DTYPE_F16:
        return embedding_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<int64_t *>(index), reinterpret_cast<const llaisys::fp16_t *>(weight), size, weight_size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu