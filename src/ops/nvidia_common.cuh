#pragma once

#include "llaisys.h"
#include "utils/types.hpp"
#include "utils/check.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

namespace llaisys::ops::nvidia {

inline void checkCuda(cudaError_t error, const char *expr) {
    if (error != cudaSuccess) {
        std::cerr << "[ERROR] CUDA call failed: " << expr << ", error="
                  << cudaGetErrorString(error) << std::endl;
        throw std::runtime_error("CUDA runtime error");
    }
}

#define LLAISYS_CUDA_CHECK(EXPR) ::llaisys::ops::nvidia::checkCuda((EXPR), #EXPR)

inline int gridSize(size_t n, int block_size = 256) {
    return static_cast<int>((n + block_size - 1) / block_size);
}

__device__ __forceinline__ float toFloat(float v) {
    return v;
}

__device__ __forceinline__ float toFloat(llaisys::fp16_t v) {
    return __half2float(__ushort_as_half(v._v));
}

__device__ __forceinline__ float toFloat(llaisys::bf16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v._v));
}

template <typename T>
__device__ __forceinline__ T fromFloat(float v);

template <>
__device__ __forceinline__ float fromFloat<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ llaisys::fp16_t fromFloat<llaisys::fp16_t>(float v) {
    llaisys::fp16_t out;
    out._v = __half_as_ushort(__float2half_rn(v));
    return out;
}

template <>
__device__ __forceinline__ llaisys::bf16_t fromFloat<llaisys::bf16_t>(float v) {
    llaisys::bf16_t out;
    out._v = __bfloat16_as_ushort(__float2bfloat16(v));
    return out;
}

} // namespace llaisys::ops::nvidia
