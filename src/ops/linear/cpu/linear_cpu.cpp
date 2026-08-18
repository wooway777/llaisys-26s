#include "linear_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>


template <typename T>
void linear_(T *out, const T *in, const T *weight, const T *bias, size_t shape_A, size_t shape_B, size_t shape_C) {
    for(size_t i =0;i < shape_A;i++)//A
    {
        for(size_t j=0;j<shape_B;j++)//B
        {
            float acc = bias == nullptr
            ? 0.0f
            : llaisys::utils::cast<float>(bias[j]);
            for(size_t k=0;k<shape_C;k++)//C
            {
                acc += llaisys::utils::cast<float>(in[i*shape_C+k]) * 
                       llaisys::utils::cast<float>(weight[j*shape_C+k]);
            }
            out[i*shape_B+j] = llaisys::utils::cast<T>(acc);
            }
        }
    }

namespace llaisys::ops::cpu {
void linear(std::byte *out,const std::byte *in,const std::byte *weight,const std::byte *bias, llaisysDataType_t type, size_t shape_A, size_t shape_B, size_t shape_C) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), reinterpret_cast<const float *>(bias), shape_A, shape_B, shape_C);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), reinterpret_cast<const llaisys::bf16_t *>(weight), reinterpret_cast<const llaisys::bf16_t *>(bias), shape_A, shape_B, shape_C);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), reinterpret_cast<const llaisys::fp16_t *>(weight), reinterpret_cast<const llaisys::fp16_t *>(bias), shape_A, shape_B, shape_C);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu

