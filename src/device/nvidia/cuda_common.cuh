#pragma once

#include "../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

namespace llaisys::device::nvidia {

// Host-side helper: surface kernel launch / async errors immediately.
inline void check_cuda_launch(const char *what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[ERROR] CUDA launch %s: %s\n", what, cudaGetErrorString(err));
        throw std::runtime_error(std::string("CUDA launch ") + what);
    }
}

// Storage-only 16-bit float (llaisys::fp16_t) has the same IEEE-754 half layout
// as CUDA's __half, so we reinterpret the bits and let hardware do the work.
__device__ __forceinline__ float f16_to_f32(llaisys::fp16_t v) {
    const __half h = *reinterpret_cast<const __half *>(&v);
    return __half2float(h);
}

// Round-to-nearest-even, matching PyTorch / the CPU implementation in types.cpp.
__device__ __forceinline__ llaisys::fp16_t f32_to_f16(float v) {
    const __half h = __float2half_rn(v);
    return *reinterpret_cast<const llaisys::fp16_t *>(&h);
}

// Storage-only bfloat16 (llaisys::bf16_t) has the same layout as CUDA's __nv_bfloat16.
__device__ __forceinline__ float bf16_to_f32(llaisys::bf16_t v) {
    const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16 *>(&v);
    return __bfloat162float(b);
}

// Round-to-nearest-even, matching PyTorch / the CPU implementation in types.cpp.
__device__ __forceinline__ llaisys::bf16_t f32_to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const llaisys::bf16_t *>(&b);
}

// Load any supported dtype as f32: comparisons and accumulations happen in f32
// exactly like the CPU kernels (utils::cast<float>).
template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_float<llaisys::fp16_t>(llaisys::fp16_t v) {
    return f16_to_f32(v);
}

template <>
__device__ __forceinline__ float to_float<llaisys::bf16_t>(llaisys::bf16_t v) {
    return bf16_to_f32(v);
}

// Round an f32 value back to the target dtype (utils::cast<T>).
template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ llaisys::fp16_t from_float<llaisys::fp16_t>(float v) {
    return f32_to_f16(v);
}

template <>
__device__ __forceinline__ llaisys::bf16_t from_float<llaisys::bf16_t>(float v) {
    return f32_to_bf16(v);
}

} // namespace llaisys::device::nvidia
