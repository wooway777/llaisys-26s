#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <cstdint>

// 查找一维数组中第一个最大值及其索引。
template <typename T>
void argmax_(
    int64_t *max_idx,
    T *max_val,
    const T *vals,
    size_t numel) {
    ASSERT(numel > 0, "Argmax: input tensor must not be empty.");

    size_t best_idx = 0;
    float best_val = llaisys::utils::cast<float>(vals[0]);

    for (size_t i = 1; i < numel; ++i) {
        const float current = llaisys::utils::cast<float>(vals[i]);

        // 保留第一个最大值的索引。
        if (current > best_val) {
            best_val = current;
            best_idx = i;
        }
    }

    max_idx[0] = static_cast<int64_t>(best_idx);
    max_val[0] = vals[best_idx];
}

namespace llaisys::ops::cpu {

void argmax(
    std::byte *max_idx,
    std::byte *max_val,
    const std::byte *vals,
    llaisysDataType_t type,
    size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return argmax_(
            reinterpret_cast<int64_t *>(max_idx),
            reinterpret_cast<float *>(max_val),
            reinterpret_cast<const float *>(vals),
            numel);

    case LLAISYS_DTYPE_F16:
        return argmax_(
            reinterpret_cast<int64_t *>(max_idx),
            reinterpret_cast<llaisys::fp16_t *>(max_val),
            reinterpret_cast<const llaisys::fp16_t *>(vals),
            numel);

    case LLAISYS_DTYPE_BF16:
        return argmax_(
            reinterpret_cast<int64_t *>(max_idx),
            reinterpret_cast<llaisys::bf16_t *>(max_val),
            reinterpret_cast<const llaisys::bf16_t *>(vals),
            numel);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
