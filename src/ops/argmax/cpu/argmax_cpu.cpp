#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <type_traits>

namespace {

template <typename T>
float comparison_value(T value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<float>(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    size_t best_idx = 0;
    float best = comparison_value(vals[0]);

    for (size_t i = 1; i < numel; ++i) {
        const float current = comparison_value(vals[i]);
        if (current > best) {
            best = current;
            best_idx = i;
        }
    }

    *max_idx = static_cast<int64_t>(best_idx);
    *max_val = vals[best_idx];
}

} // namespace

namespace llaisys::ops::cpu {

void argmax(
    int64_t *max_idx,
    std::byte *max_val,
    const std::byte *vals,
    llaisysDataType_t dtype,
    size_t numel) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return argmax_(
            max_idx,
            reinterpret_cast<float *>(max_val),
            reinterpret_cast<const float *>(vals),
            numel);
    case LLAISYS_DTYPE_F16:
        return argmax_(
            max_idx,
            reinterpret_cast<fp16_t *>(max_val),
            reinterpret_cast<const fp16_t *>(vals),
            numel);
    case LLAISYS_DTYPE_BF16:
        return argmax_(
            max_idx,
            reinterpret_cast<bf16_t *>(max_val),
            reinterpret_cast<const bf16_t *>(vals),
            numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
