#pragma once

#include "llaisys.h"

#include <mc_runtime.h>
#include <common/maca_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaisys::ops::metax {

// bf16 <-> float（device 内联，位操作）
__device__ inline float bf16_to_float(uint16_t v) {
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(v) << 16;
    return cvt.f;
}
__device__ inline uint16_t float_to_bf16(float f) {
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = f;
    const uint32_t rounding_bias = 0x00007FFF + ((cvt.u >> 16) & 1);
    return static_cast<uint16_t>((cvt.u + rounding_bias) >> 16);
}

// fp16 <-> float（复用 MACA __half API）
__device__ inline float fp16_to_float(uint16_t v) {
    return __half2float(__short_as_half(static_cast<short>(v)));
}
__device__ inline uint16_t float_to_fp16(float f) {
    return static_cast<uint16_t>(__half_as_short(__float2half(f)));
}

// 通用转换：kernel 模板里用 to_float / from_float
template <typename T>
__device__ inline float to_float(T v) {
    if constexpr (std::is_same_v<T, llaisys::bf16_t>) {
        return bf16_to_float(v._v);
    } else if constexpr (std::is_same_v<T, llaisys::fp16_t>) {
        return fp16_to_float(v._v);
    } else {
        return static_cast<float>(v);
    }
}

template <typename T>
__device__ inline T from_float(float f) {
    if constexpr (std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::bf16_t{float_to_bf16(f)};
    } else if constexpr (std::is_same_v<T, llaisys::fp16_t>) {
        return llaisys::fp16_t{float_to_fp16(f)};
    } else {
        return static_cast<T>(f);
    }
}

} // namespace llaisys::ops::metax
