#pragma once

// Device-side helpers shared by all Iluvatar CoreX operator kernels.
//
// These bit-exactly replicate the conversions in src/utils/types.hpp so that
// the iXcc-compiled kernels produce byte-identical results to the CPU
// reference. We do NOT use __half/__nv_bfloat16 arithmetic here: all arithmetic
// happens in float32 and conversions only happen at element boundaries,
// mirroring the CPU ops. The fp32 <-> bf16/fp16 roundings use
// round-to-nearest-even bit manipulation, matching the CPU implementations.
//
// The CoreX SDK (iXcc) is a drop-in replacement for nvcc, so the kernels below
// are written in plain CUDA and compiled unchanged; the same bit-level
// alignment arguments as the NVIDIA backend (src/ops/nvidia/nvidia_common.cuh)
// apply.

#include "../../utils.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace llaisys::ops::iluvatar {

// bf16 -> fp32: zero-extend the 16-bit value into the upper half of fp32.
__device__ __forceinline__ float bf16_to_f32_device(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

// fp32 -> bf16: round-to-nearest-even, identical to f32_to_bf16 in types.hpp.
__device__ __forceinline__ uint16_t f32_to_bf16_device(float val) {
    uint32_t bits = __float_as_uint(val);
    const uint32_t rounding_bias = 0x00007FFF + ((bits >> 16) & 1);
    return uint16_t((bits + rounding_bias) >> 16);
}

// fp16 -> fp32: bit-exact port of f16_to_f32 in types.hpp.
__device__ __forceinline__ float f16_to_f32_device(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000) << 16);
    int32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;

    uint32_t f32;
    if (exponent == 31) {
        if (mantissa != 0) {
            f32 = sign | 0x7F800000 | (mantissa << 13);
        } else {
            f32 = sign | 0x7F800000;
        }
    } else if (exponent == 0) {
        if (mantissa == 0) {
            f32 = sign;
        } else {
            exponent = -14;
            while ((mantissa & 0x400) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FF;
            f32 = sign | (uint32_t(exponent + 127) << 23) | (mantissa << 13);
        }
    } else {
        f32 = sign | (uint32_t(exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    return __uint_as_float(f32);
}

// fp32 -> fp16: bit-exact port of f32_to_f16 in types.hpp (truncation, not RNE).
__device__ __forceinline__ uint16_t f32_to_f16_device(float val) {
    uint32_t f32 = __float_as_uint(val);
    uint16_t sign = (f32 >> 16) & 0x8000;
    int32_t exponent = ((f32 >> 23) & 0xFF) - 127;
    uint32_t mantissa = f32 & 0x7FFFFF;

    if (exponent >= 16) {
        if (exponent == 128 && mantissa != 0) {
            return uint16_t(sign | 0x7E00);
        }
        return uint16_t(sign | 0x7C00);
    } else if (exponent >= -14) {
        return uint16_t(sign | uint16_t((exponent + 15) << 10) | uint16_t(mantissa >> 13));
    } else if (exponent >= -24) {
        mantissa |= 0x800000;
        mantissa >>= (-14 - exponent);
        return uint16_t(sign | uint16_t(mantissa >> 13));
    } else {
        return uint16_t(sign);
    }
}

// `expf` on the host. glibc's expf is correctly rounded, so computing in double
// precision and rounding to float reproduces it exactly (verified: 0 mismatches
// over 3M samples). The same trick is NOT valid for cosf/sinf: glibc's are not
// correctly rounded, so `(float)cos((double)x)` differs by 1 ulp on ~1% of
// inputs. Any kernel needing glibc-identical trig (e.g. rope) must precompute
// the cos/sin table on the host with glibc and upload it.
__device__ __forceinline__ float expf_host(float x) { return (float)exp((double)x); }
// sqrtf and plain fp32 division are IEEE correctly rounded on both CPU and GPU,
// so `1.f / sqrtf(x)` is already bit-identical (verified) - no wrapper needed.

// Element conversion dispatchers: all arithmetic runs in float32, conversions
// happen only at element boundaries (same as the CPU ops).
template <typename T>
__device__ __forceinline__ float to_f32(T val) {
    if constexpr (std::is_same_v<T, float>) {
        return val;
    } else if constexpr (std::is_same_v<T, llaisys::bf16_t>) {
        return bf16_to_f32_device(val._v);
    } else if constexpr (std::is_same_v<T, llaisys::fp16_t>) {
        return f16_to_f32_device(val._v);
    } else {
        return static_cast<float>(val);
    }
}

template <typename T>
__device__ __forceinline__ T from_f32(float val) {
    if constexpr (std::is_same_v<T, float>) {
        return val;
    } else if constexpr (std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::bf16_t{f32_to_bf16_device(val)};
    } else if constexpr (std::is_same_v<T, llaisys::fp16_t>) {
        return llaisys::fp16_t{f32_to_f16_device(val)};
    } else {
        return static_cast<T>(val);
    }
}

} // namespace llaisys::ops::iluvatar
