#pragma once


#include "../utils.hpp"

#include <cstdint>

namespace llaisys::ops::nvidia {

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    int32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FFu;

    uint32_t f32;
    if (exponent == 31) {
        f32 = sign | 0x7F800000u | (mantissa << 13);
    } else if (exponent == 0) {
        if (mantissa == 0) {
            f32 = sign;
        } else {
            exponent = -14;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            f32 = sign | static_cast<uint32_t>((exponent + 127) << 23) | (mantissa << 13);
        }
    } else {
        f32 = sign | static_cast<uint32_t>((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    return __uint_as_float(f32);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float val) {
    const uint32_t f32 = __float_as_uint(val);
    const uint16_t sign = static_cast<uint16_t>((f32 >> 16) & 0x8000u);
    const int32_t exponent = static_cast<int32_t>((f32 >> 23) & 0xFFu) - 127;
    uint32_t mantissa = f32 & 0x7FFFFFu;

    if (exponent >= 16) {
        if (exponent == 128 && mantissa != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    } else if (exponent >= -14) {
        return static_cast<uint16_t>(sign | static_cast<uint32_t>((exponent + 15) << 10) | (mantissa >> 13));
    } else if (exponent >= -24) {
        mantissa |= 0x800000u;
        mantissa >>= (-14 - exponent);
        return static_cast<uint16_t>(sign | (mantissa >> 13));
    }
    return sign;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float val) {
    const uint32_t bits = __float_as_uint(val);
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}


template <typename T>
__device__ __forceinline__ float to_f32(T v) {
    return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float to_f32<fp16_t>(fp16_t v) {
    return f16_bits_to_f32(v._v);
}
template <>
__device__ __forceinline__ float to_f32<bf16_t>(bf16_t v) {
    return bf16_bits_to_f32(v._v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v) {
    return static_cast<T>(v);
}
template <>
__device__ __forceinline__ fp16_t from_f32<fp16_t>(float v) {
    return fp16_t{f32_to_f16_bits(v)};
}
template <>
__device__ __forceinline__ bf16_t from_f32<bf16_t>(float v) {
    return bf16_t{f32_to_bf16_bits(v)};
}

} // namespace llaisys::ops::nvidia
