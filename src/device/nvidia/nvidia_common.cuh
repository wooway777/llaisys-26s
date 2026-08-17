#pragma once

#include "../../utils.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <iostream>
#include <stdexcept>

// Convert CUDA native half-precision types to/from float.
// All half-precision computations are done in float32 for numerical stability.
template <typename T>
__device__ inline float toFloat(T val);
template <typename T>
__device__ inline T fromFloat(float val);

template <>
__device__ inline float toFloat<float>(float val) {
    return val;
}
template <>
__device__ inline float fromFloat<float>(float val) {
    return val;
}

template <>
__device__ inline float toFloat<__half>(__half val) {
    return __half2float(val);
}
template <>
__device__ inline __half fromFloat<__half>(float val) {
    return __float2half(val);
}

template <>
__device__ inline float toFloat<__nv_bfloat16>(__nv_bfloat16 val) {
    return __bfloat162float(val);
}
template <>
__device__ inline __nv_bfloat16 fromFloat<__nv_bfloat16>(float val) {
    return __float2bfloat16(val);
}

inline void checkCudaError(cudaError_t err) {
    if (err != cudaSuccess) {
        std::cerr << "[ERROR] CUDA error: " << cudaGetErrorString(err) << EXCEPTION_LOCATION_MSG << std::endl;
        throw std::runtime_error("CUDA error");
    }
}
