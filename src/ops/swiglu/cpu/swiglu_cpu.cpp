#include "swiglu_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <type_traits>

namespace {

template <typename T>
float as_float(T value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<float>(value);
    } 
    else {
        return static_cast<float>(value);
    }
}

template <typename T>
T from_float(float value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<T>(value);
    } 
    else {
        return static_cast<T>(value);
    }
}

template <typename T>
void swiglu_(T *out, const T *gate, const T *up, size_t numel) {
    for (size_t i = 0; i < numel; ++i) {
        const float gate_value = as_float(gate[i]);
        const float up_value = as_float(up[i]);
        const float silu = gate_value / (1.0f + std::exp(-gate_value));
        out[i] = from_float<T>(up_value * silu);
    }
}

} // namespace

namespace llaisys::ops::cpu {

void swiglu(
    std::byte *out,
    const std::byte *gate,
    const std::byte *up,
    llaisysDataType_t dtype,
    size_t numel) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return swiglu_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(gate),
            reinterpret_cast<const float *>(up),
            numel);
    case LLAISYS_DTYPE_F16:
        return swiglu_(
            reinterpret_cast<fp16_t *>(out),
            reinterpret_cast<const fp16_t *>(gate),
            reinterpret_cast<const fp16_t *>(up),
            numel);
    case LLAISYS_DTYPE_BF16:
        return swiglu_(
            reinterpret_cast<bf16_t *>(out),
            reinterpret_cast<const bf16_t *>(gate),
            reinterpret_cast<const bf16_t *>(up),
            numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
