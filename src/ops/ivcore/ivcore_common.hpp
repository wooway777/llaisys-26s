#pragma once

// Iluvatar 智铠100 / MR-V100 独立后端（CoreX SDK）的算子公共设施。
// 自包含：只依赖 llaisys.h + CoreX 提供的 CUDA 兼容运行时头，不依赖 nvidia 后端。
//
// 平台要点（实测 MR-V100, compute capability 7.1, arch ivcore11）：
//   - warpSize = 64（不是 NVIDIA 的 32），块大小取 64 的倍数；
//   - 内存访问不支持 128-bit/64-bit 向量化：float4/uint4/float2 会被后端拆成
//     一个个 32-bit 访问。因此元素级算子一律用「每线程一个元素 + warp 内连续
//     地址」（完美合并），并把 dtype 分支提到内层循环之外；
//   - bf16/f16 的 float 互转用 CoreX 原生指令（__half2float / __bfloat162float 等）。

#include "llaisys.h"

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace llaisys::ops::ivcore {

// 每块线程数：8 个 64 线程 warp
constexpr int kBlock = 512;
// grid-stride 网格上限，避免超大张量溢出 gridDim 上限
constexpr int kMaxGrid = 65535;

// 元素字节数：本作业算子只涉及 f32 / bf16 / f16
__host__ __device__ __forceinline__ size_t esize(llaisysDataType_t type) {
    return (type == LLAISYS_DTYPE_F32) ? 4 : 2;
}

// ---- 标量转换：f32 直读；bf16/f16 走 CoreX 原生转换指令 ----

__device__ __forceinline__ float ld_float(const std::byte *p, llaisysDataType_t type) {
    if (type == LLAISYS_DTYPE_F32) {
        return *reinterpret_cast<const float *>(p);
    }
    const uint16_t bits = *reinterpret_cast<const uint16_t *>(p);
    if (type == LLAISYS_DTYPE_BF16) {
        return __bfloat162float(__ushort_as_bfloat16(bits));
    }
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void st_float(std::byte *p, llaisysDataType_t type, float v) {
    if (type == LLAISYS_DTYPE_F32) {
        *reinterpret_cast<float *>(p) = v;
        return;
    }
    uint16_t bits;
    if (type == LLAISYS_DTYPE_BF16) {
        bits = __bfloat16_as_ushort(__float2bfloat16(v));
    } else {
        bits = __half_as_ushort(__float2half(v));
    }
    *reinterpret_cast<uint16_t *>(p) = bits;
}

// ---- dtype 专用访问器：把 (字节指针, 元素下标) 映射为 float / 写回 ----
// 供 self_attention / linear 等模板化内核复用，类型分支在编译期消除。

struct F32IO {
    static constexpr llaisysDataType_t kType = LLAISYS_DTYPE_F32;
    static __device__ __forceinline__ float ld(const std::byte *p, size_t i) {
        return reinterpret_cast<const float *>(p)[i];
    }
    static __device__ __forceinline__ void st(std::byte *p, size_t i, float v) {
        reinterpret_cast<float *>(p)[i] = v;
    }
};

struct BF16IO {
    static constexpr llaisysDataType_t kType = LLAISYS_DTYPE_BF16;
    static __device__ __forceinline__ float ld(const std::byte *p, size_t i) {
        return __bfloat162float(__ushort_as_bfloat16(reinterpret_cast<const uint16_t *>(p)[i]));
    }
    static __device__ __forceinline__ void st(std::byte *p, size_t i, float v) {
        reinterpret_cast<uint16_t *>(p)[i] = __bfloat16_as_ushort(__float2bfloat16(v));
    }
};

struct F16IO {
    static constexpr llaisysDataType_t kType = LLAISYS_DTYPE_F16;
    static __device__ __forceinline__ float ld(const std::byte *p, size_t i) {
        return __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(p)[i]));
    }
    static __device__ __forceinline__ void st(std::byte *p, size_t i, float v) {
        reinterpret_cast<uint16_t *>(p)[i] = __half_as_ushort(__float2half(v));
    }
};

// 每个算子返回前同步一次，保证结果就绪（模型里后续用 device memcpy）
inline void sync() { cudaDeviceSynchronize(); }

} // namespace llaisys::ops::ivcore
