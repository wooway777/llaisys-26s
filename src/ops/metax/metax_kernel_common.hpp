#pragma once

#include "llaisys.h"

#include <maca_bfloat16.h>
#include <maca_fp16.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace llaisys::device::metax::detail {

using bfloat16 = __maca_bfloat16;

inline mcStream_t stream(llaisysStream_t value) {
    return static_cast<mcStream_t>(value);
}

inline void check(mcError_t status, const char *operation) {
    if (status != mcSuccess) {
        throw std::runtime_error(std::string(operation) + " (MXMACA status " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

inline void checkLaunch(const char *operation) {
    check(mcGetLastError(), operation);
}

template <typename T>
__device__ inline float toFloat(T value) {
    return static_cast<float>(value);
}

template <>
__device__ inline float toFloat<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ inline float toFloat<bfloat16>(bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ inline T fromFloat(float value) {
    return static_cast<T>(value);
}

template <>
__device__ inline __half fromFloat<__half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ inline bfloat16 fromFloat<bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

inline unsigned int gridSize(size_t count, unsigned int block_size) {
    return static_cast<unsigned int>((count + block_size - 1) / block_size);
}

} // namespace llaisys::device::metax::detail
