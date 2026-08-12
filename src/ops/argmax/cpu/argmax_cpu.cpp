#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace {

template <typename T>
void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    size_t best_index = 0;
    float best_value = llaisys::utils::cast<float>(vals[0]);
    for (size_t i = 1; i < numel; ++i) {
        const float candidate = llaisys::utils::cast<float>(vals[i]);
        if ((std::isnan(candidate) && !std::isnan(best_value))
            || (!std::isnan(candidate) && candidate > best_value)) {
            best_index = i;
            best_value = candidate;
        }
    }
    max_idx[0] = static_cast<int64_t>(best_index);
    max_val[0] = vals[best_index];
}

} // namespace

namespace llaisys::ops::cpu {
void argmax(std::byte *max_idx,
            std::byte *max_val,
            const std::byte *vals,
            llaisysDataType_t dtype,
            size_t numel) {
    auto *index = reinterpret_cast<int64_t *>(max_idx);
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return argmax_(index,
                       reinterpret_cast<float *>(max_val),
                       reinterpret_cast<const float *>(vals),
                       numel);
    case LLAISYS_DTYPE_F16:
        return argmax_(index,
                       reinterpret_cast<fp16_t *>(max_val),
                       reinterpret_cast<const fp16_t *>(vals),
                       numel);
    case LLAISYS_DTYPE_BF16:
        return argmax_(index,
                       reinterpret_cast<bf16_t *>(max_val),
                       reinterpret_cast<const bf16_t *>(vals),
                       numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
