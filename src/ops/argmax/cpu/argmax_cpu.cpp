#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    // 初始化：假设第 0 个元素最大
    float current_max = llaisys::utils::cast<float>(vals[0]);
    size_t current_idx = 0;

    // 遍历找最大值
    for (size_t i = 1; i < numel; i++) {
        float val = llaisys::utils::cast<float>(vals[i]);
        if (val > current_max) {
            current_max = val;
            current_idx = i;
        }
    }

    // 写回结果
    max_idx[0] = static_cast<int64_t>(current_idx);
    max_val[0] = llaisys::utils::cast<T>(current_max);
}

namespace llaisys::ops::cpu {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t vals_dtype, size_t numel) {
    auto *idx_ptr = reinterpret_cast<int64_t *>(max_idx);

    switch (vals_dtype) {
    case LLAISYS_DTYPE_F32:
        return argmax_(idx_ptr, reinterpret_cast<float *>(max_val),
                       reinterpret_cast<const float *>(vals), numel);
    case LLAISYS_DTYPE_BF16:
        return argmax_(idx_ptr, reinterpret_cast<llaisys::bf16_t *>(max_val),
                       reinterpret_cast<const llaisys::bf16_t *>(vals), numel);
    case LLAISYS_DTYPE_F16:
        return argmax_(idx_ptr, reinterpret_cast<llaisys::fp16_t *>(max_val),
                       reinterpret_cast<const llaisys::fp16_t *>(vals), numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(vals_dtype);
    }
}
} // namespace llaisys::ops::cpu
