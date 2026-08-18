// 作业4（国产卡部分）：CoreX 算子公共头。
// 天垓 CoreX 是 CUDA 兼容架构：核函数用 __global__/__device__ 写，
// 通过 CoreX 的 clang++（-x ivcore）编译。这里放算子间共享的工具：
//   toFloat<T>/fromFloat<T>：把 fp16/bf16 转 float 计算，结果再转回
//   currentStream()：拿框架当前流的句柄（所有算子都进这条流，保证顺序）
//   checkKernel()：启动核函数后检查异步错误
#pragma once

#include "../core/llaisys_core.hpp"
#include "../device/corex/corex_check.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace llaisys::ops::corex {

template <typename T>
__device__ inline float toFloat(T value);

template <>
__device__ inline float toFloat<float>(float value) {
    return value;
}

template <>
__device__ inline float toFloat<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ inline float toFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ inline T fromFloat(float value);

template <>
__device__ inline float fromFloat<float>(float value) {
    return value;
}

template <>
__device__ inline __half fromFloat<__half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ inline __nv_bfloat16 fromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

// 框架创建的流（见 Runtime::stream()），所有算子共用保证先后顺序
inline cudaStream_t currentStream() {
    return reinterpret_cast<cudaStream_t>(
        llaisys::core::context().runtime().stream());
}

inline void checkKernel() {
    COREX_CHECK(cudaGetLastError());
}

constexpr int BLOCK_SIZE = 256;

} // namespace llaisys::ops::corex
