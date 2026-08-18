#pragma once

#include "../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace llaisys::ops::nvidia::detail {

inline void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline void check_launch(const char *operation) {
    check_cuda(cudaGetLastError(), operation);
}

template <typename T>
__device__ inline float to_float(T value);

template <>
__device__ inline float to_float(float value) { return value; }

template <>
__device__ inline float to_float(__half value) { return __half2float(value); }

template <>
__device__ inline float to_float(__nv_bfloat16 value) { return __bfloat162float(value); }

template <typename T>
__device__ inline T from_float(float value);

template <>
__device__ inline float from_float(float value) { return value; }

template <>
__device__ inline __half from_float(float value) { return __float2half_rn(value); }

template <>
__device__ inline __nv_bfloat16 from_float(float value) { return __float2bfloat16_rn(value); }

inline int blocks_for(size_t count, int threads = 256) {
    return static_cast<int>((count + static_cast<size_t>(threads) - 1) / threads);
}

} // namespace llaisys::ops::nvidia::detail
