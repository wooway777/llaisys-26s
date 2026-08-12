#pragma once

#include "llaisys.h"

#include <mcr/mc_runtime.h>
#include <maca_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace llaisys::ops::metax::common {

struct F16 {
    uint16_t bits;
};

struct BFloat16 {
    uint16_t bits;
};

template <typename T>
__device__ float toFloat(T value);

template <>
__device__ inline float toFloat<float>(float value) {
    return value;
}

template <>
__device__ inline float toFloat<F16>(F16 value) {
    return __half2float(
        *reinterpret_cast<const __half *>(&value.bits));
}

template <>
__device__ inline float toFloat<BFloat16>(BFloat16 value) {
    return __uint_as_float(
        static_cast<uint32_t>(value.bits) << 16);
}

template <typename T>
__device__ T fromFloat(float value);

template <>
__device__ inline float fromFloat<float>(float value) {
    return value;
}

template <>
__device__ inline F16 fromFloat<F16>(float value) {
    const __half converted = __float2half_rn(value);
    return F16{
        *reinterpret_cast<const uint16_t *>(&converted)};
}

template <>
__device__ inline BFloat16 fromFloat<BFloat16>(float value) {
    uint32_t bits = __float_as_uint(value);
    const uint32_t rounding_bias =
        0x7FFFu + ((bits >> 16) & 1u);

    return BFloat16{
        static_cast<uint16_t>(
            (bits + rounding_bias) >> 16)};
}

inline void checkLaunch(const char *operation) {
    const mcError_t status = mcGetLastError();

    if (status != mcSuccess) {
        throw std::runtime_error(
            std::string(operation) +
            " launch failed: " +
            mcGetErrorString(status));
    }
}

template <typename Function>
inline void dispatchFloatType(
    llaisysDataType_t dtype,
    Function function) {

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        function(static_cast<float *>(nullptr));
        return;

    case LLAISYS_DTYPE_F16:
        function(static_cast<F16 *>(nullptr));
        return;

    case LLAISYS_DTYPE_BF16:
        function(static_cast<BFloat16 *>(nullptr));
        return;

    default:
        throw std::invalid_argument(
            "Unsupported MetaX floating-point type");
    }
}

} // namespace llaisys::ops::metax::common
