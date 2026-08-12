#pragma once

#include "llaisys.h"

#include <mcr/mc_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaisys::ops::metax {

inline void checkMc(mcError_t err, const char *expr) {
    if (err != mcSuccess) {
        const char *msg = mcGetErrorString(err);
        throw std::runtime_error(
            std::string("MXMACA runtime error from ") + expr + ": " +
            (msg == nullptr ? "unknown" : msg));
    }
}

#define LLAISYS_MC_CHECK(expr) ::llaisys::ops::metax::checkMc((expr), #expr)

inline void checkSupportedFloatDtype(llaisysDataType_t dtype) {
    if (dtype != LLAISYS_DTYPE_F32 &&
        dtype != LLAISYS_DTYPE_F16 &&
        dtype != LLAISYS_DTYPE_BF16) {
        throw std::invalid_argument("METAX op only supports f32/f16/bf16 for now");
    }
}

inline int blocksFor(size_t n, int threads = 256) {
    return static_cast<int>((n + threads - 1) / threads);
}

inline mcStream_t toMcStream(llaisysStream_t stream) {
    return reinterpret_cast<mcStream_t>(stream);
}

__device__ inline float bf16ToF32(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    return __uint_as_float(bits);
}

__device__ inline uint16_t f32ToBf16(float value) {
    uint32_t bits = __float_as_uint(value);
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ inline float roundToTf32(float value) {
    uint32_t bits = __float_as_uint(value);
    uint32_t rounding_bias = 0x00000FFFu + ((bits >> 13) & 1u);
    bits = (bits + rounding_bias) & 0xFFFFE000u;
    return __uint_as_float(bits);
}

__device__ inline float maybeTf32(float value, llaisysDataType_t dtype) {
    return dtype == LLAISYS_DTYPE_F32 ? roundToTf32(value) : value;
}

__device__ inline float loadScalar(
    const std::byte *base,
    size_t idx,
    llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return reinterpret_cast<const float *>(base)[idx];
    case LLAISYS_DTYPE_F16:
        return static_cast<float>(reinterpret_cast<const _Float16 *>(base)[idx]);
    case LLAISYS_DTYPE_BF16:
        return bf16ToF32(reinterpret_cast<const uint16_t *>(base)[idx]);
    default:
        return 0.0f;
    }
}

__device__ inline void storeScalar(
    std::byte *base,
    size_t idx,
    llaisysDataType_t dtype,
    float value) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        reinterpret_cast<float *>(base)[idx] = value;
        break;
    case LLAISYS_DTYPE_F16:
        reinterpret_cast<_Float16 *>(base)[idx] = static_cast<_Float16>(value);
        break;
    case LLAISYS_DTYPE_BF16:
        reinterpret_cast<uint16_t *>(base)[idx] = f32ToBf16(value);
        break;
    default:
        break;
    }
}

} // namespace llaisys::ops::metax
