#pragma once
// 作业4 NVIDIA 算子公共工具：CUDA 类型分发 + 网格配置 + 错误检查。
// 与 src/ops/cpu_common.hpp 一一对应，让 7 个算子的 CUDA 实现保持同样简洁。
#include "llaisys.h"
#include "../utils.hpp"

#include <cstdio>
#include <stdexcept>

#include <cuda_runtime.h>
#include <cuda_fp16.h>   // __half（fp16）
#include <cuda_bf16.h>   // __nv_bfloat16（bf16）

namespace llaisys::ops::nvidia {

// 每个 block 的线程数（取 128，既够并行又不浪费）
inline constexpr int kThreads = 128;

// 按元素总数向上取整算出网格大小（至少 1 个 block）
inline void config(size_t numel, int &blocks, int &threads) {
    threads = kThreads;
    blocks = (int)((numel + kThreads - 1) / kThreads);
    if (blocks < 1) blocks = 1;
}

// 打印并抛出 CUDA 错误（kernel 是异步的，必须用 cudaGetLastError 及时抓住）
inline void checkCuda(cudaError_t err, const char *file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA] %s at %s:%d\n", cudaGetErrorString(err), file, line);
        throw std::runtime_error("CUDA error");
    }
}

} // namespace llaisys::ops::nvidia

// 宿主侧检查宏：CUDA_CHECK(cudaMalloc(...)) / CUDA_CHECK(cudaGetLastError())
#define CUDA_CHECK(call) llaisys::ops::nvidia::checkCuda((call), __FILE__, __LINE__)

// 类型分发宏：按 dtype 实例化宿主包装函数 HOST<T>，一次性覆盖 f32/bf16/f16。
// __nv_bfloat16 / __half 与框架的 bf16_t / fp16_t 内存布局一致(2字节)，可直接 reinterpret。
// 用法：NVIDIA_DISPATCH(type, launch, 参数...);
#define NVIDIA_DISPATCH(TYPE, HOST, ...)            \
    switch (TYPE) {                                  \
    case LLAISYS_DTYPE_F32:                          \
        return HOST<float>(__VA_ARGS__);            \
    case LLAISYS_DTYPE_BF16:                         \
        return HOST<__nv_bfloat16>(__VA_ARGS__);    \
    case LLAISYS_DTYPE_F16:                          \
        return HOST<__half>(__VA_ARGS__);           \
    default:                                         \
        EXCEPTION_UNSUPPORTED_DATATYPE(TYPE);       \
    }
