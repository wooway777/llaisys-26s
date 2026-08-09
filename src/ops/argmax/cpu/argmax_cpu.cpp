#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

#include <cstdint>

template<typename T>
void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    if (numel == 0) {
        return;
    }
    size_t max_index = 0;
    float max_value = llaisys::utils::cast<float>(vals[0]);
    for (size_t i = 1; i < numel; i++) {
        float value = llaisys::utils::cast<float>(vals[i]);
        if (value > max_value) {
            max_value = value;
            max_index = i;
        }
    }
    *max_idx = static_cast<int64_t>(max_index);
    *max_val = vals[max_index];
}

namespace llaisys::ops::cpu {
    void argmax(std::byte *max_idx,std::byte *max_val,const std::byte *vals,llaisysDataType_t type,size_t numel) {
        switch (type) {
        case LLAISYS_DTYPE_F32:
            return argmax_(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<float *>(max_val),
                           reinterpret_cast<const float *>(vals), numel);
        case LLAISYS_DTYPE_BF16:
            return argmax_(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<bf16_t *>(max_val),
                           reinterpret_cast<const bf16_t *>(vals), numel);
        case LLAISYS_DTYPE_F16:
            return argmax_(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<fp16_t *>(max_val),
                           reinterpret_cast<const fp16_t *>(vals), numel);
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }
}
