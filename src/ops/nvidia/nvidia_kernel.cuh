#pragma once

#include "../../device/nvidia/nvidia_common.cuh"
#include "../../utils.hpp"

#include <cstddef>
#include <cstdint>

namespace llaisys::ops::nvidia {

constexpr size_t GPU_BLOCK_SIZE = 256;
constexpr float GPU_LOWEST_FLOAT = -3.402823466e+38F;

inline size_t gpuCeilDiv(size_t value, size_t divisor) {
    return (value + divisor - 1) / divisor;
}

template <typename T>
__device__ inline float gpuLoad(T value) {
    return static_cast<float>(value);
}

template <>
__device__ inline float gpuLoad<llaisys::fp16_t>(llaisys::fp16_t value) {
    const uint16_t half = value._v;
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000U) << 16;
    int32_t exponent = static_cast<int32_t>((half >> 10) & 0x1FU);
    uint32_t mantissa = half & 0x03FFU;

    uint32_t bits;
    if (exponent == 0x1F) {
        bits = sign | 0x7F800000U | (mantissa << 13);
    } else if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = -14;
            while ((mantissa & 0x0400U) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x03FFU;
            bits = sign | (static_cast<uint32_t>(exponent + 127) << 23) | (mantissa << 13);
        }
    } else {
        bits = sign | (static_cast<uint32_t>(exponent + 112) << 23) | (mantissa << 13);
    }

    union {
        uint32_t bits;
        float value;
    } converted{bits};
    return converted.value;
}

template <>
__device__ inline float gpuLoad<llaisys::bf16_t>(llaisys::bf16_t value) {
    union {
        uint32_t bits;
        float value;
    } converted{static_cast<uint32_t>(value._v) << 16};
    return converted.value;
}

template <typename T>
__device__ inline T gpuStore(float value) {
    return static_cast<T>(value);
}

template <>
__device__ inline llaisys::fp16_t gpuStore<llaisys::fp16_t>(float value) {
    union {
        float value;
        uint32_t bits;
    } converted{value};

    const uint16_t sign = static_cast<uint16_t>((converted.bits >> 16) & 0x8000U);
    const int32_t exponent = static_cast<int32_t>((converted.bits >> 23) & 0xFFU) - 127;
    uint32_t mantissa = converted.bits & 0x007FFFFFU;

    if (exponent >= 16) {
        if (exponent == 128 && mantissa != 0) {
            return llaisys::fp16_t{static_cast<uint16_t>(sign | 0x7E00U)};
        }
        return llaisys::fp16_t{static_cast<uint16_t>(sign | 0x7C00U)};
    }
    if (exponent >= -14) {
        const uint32_t remainder = mantissa & 0x1FFFU;
        const bool round_up = remainder > 0x1000U
                           || (remainder == 0x1000U && (mantissa & 0x2000U) != 0);
        const uint32_t rounded = (static_cast<uint32_t>(exponent + 15) << 10)
                               + (mantissa >> 13) + static_cast<uint32_t>(round_up);
        return llaisys::fp16_t{static_cast<uint16_t>(sign | rounded)};
    }
    if (exponent >= -25) {
        mantissa |= 0x00800000U;
        const uint32_t shift = static_cast<uint32_t>(-exponent - 1);
        const uint32_t remainder = mantissa & ((1U << shift) - 1U);
        const uint32_t halfway = 1U << (shift - 1U);
        mantissa >>= shift;
        const bool round_up = remainder > halfway
                           || (remainder == halfway && (mantissa & 1U) != 0);
        return llaisys::fp16_t{
            static_cast<uint16_t>(sign | static_cast<uint16_t>(mantissa + static_cast<uint32_t>(round_up)))};
    }
    return llaisys::fp16_t{sign};
}

template <>
__device__ inline llaisys::bf16_t gpuStore<llaisys::bf16_t>(float value) {
    union {
        float value;
        uint32_t bits;
    } converted{value};
    const uint32_t rounding_bias = 0x00007FFFU + ((converted.bits >> 16) & 1U);
    return llaisys::bf16_t{static_cast<uint16_t>((converted.bits + rounding_bias) >> 16)};
}

template <typename T>
__device__ inline void gpuStoreValue(T *output, size_t index, float value) {
    output[index] = gpuStore<T>(value);
}

} // namespace llaisys::ops::nvidia
