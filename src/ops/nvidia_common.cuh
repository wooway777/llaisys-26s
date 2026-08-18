#pragma once

// nvidia_common.cuh —— device 端类型转换工具头
//
// 为什么需要这个文件（而 CPU 端没有 cpu_common）：
// CUDA 是 host/device 二元模型。kernel（__global__）跑在 GPU 上，其内部调用的
// 辅助函数必须是 __device__ 标记的；host 函数（如 utils/types.cpp 里的
// _f16_to_f32 / _f32_to_bf16）编译进 libllaisys.so，GPU kernel 无法调用。
// 此外 nvcc 与 g++ 是两套编译器，host 函数没有 __device__ 修饰，nvcc 编译 .cu
// 时会报 "calling a host function from device"。
//
// 因此每个 op 的 .cu 在做 fp16/bf16 <-> float 转换时，必须有一份设备端可见、
// 带 __device__ 标记、可被 nvcc 内联的实现。本文件把这份实现集中起来给所有 op
// 共享（add / linear / rope / rms_norm / swiglu / attention / embedding / argmax
// 都 include 它），避免每个 .cu 各抄一份位级转换代码。
//
// __forceinline__ 强制内联，省去 GPU 函数调用开销（远贵于寄存器内运算）。
// 位级逻辑与 src/utils/types.cpp 保持一致，仅在 device 上重写一份。
//
// CPU 端无需此文件：CPU kernel 与 utils::cast 同处 host 地址空间、同一编译器（g++），
// 可直接 #include "../utils.hpp" 调用 utils::cast<fp16_t,float> 等模板（编译期
// if constexpr 分派，-O3 下 _f16_to_f32 会被内联进调用点），天然等价于 device 版。

#include "../utils.hpp"

#include <cstdint>
#include <type_traits>

namespace llaisys::ops::nvidia {
namespace detail {

__device__ __forceinline__ uint32_t float_to_bits(float v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));//做二进制位原样拷贝，不做数值转换
    return u;
}

__device__ __forceinline__ float bits_to_float(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

// fp16 转换为 float (复刻 src/utils/types.cpp 位级逻辑)
__device__ __forceinline__ float fp16_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FFu;

    uint32_t f32;
    if (exponent == 31) {
        if (mantissa != 0) {
            f32 = sign | 0x7F800000u | (mantissa << 13);
        } else {
            f32 = sign | 0x7F800000u;
        }
    } else if (exponent == 0) {
        if (mantissa == 0) {
            f32 = sign;
        } else {
            exponent = -14;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            f32 = sign | ((uint32_t)(exponent + 127) << 23) | (mantissa << 13);
        }
    } else {
        f32 = sign | ((uint32_t)(exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    return bits_to_float(f32);
}

// float 转换为 fp16
__device__ __forceinline__ uint16_t float_to_fp16(float val) {
    const uint32_t f32 = float_to_bits(val);
    const uint16_t sign = (uint16_t)((f32 >> 16) & 0x8000u);
    const int32_t exponent = (int32_t)((f32 >> 23) & 0xFFu) - 127;
    const uint32_t mantissa = f32 & 0x7FFFFFu;

    if (exponent >= 16) {
        if (exponent == 128 && mantissa != 0) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    } else if (exponent >= -14) {
        return (uint16_t)(sign | (uint16_t)((exponent + 15) << 10) | (uint16_t)(mantissa >> 13));
    } else if (exponent >= -24) {
        uint32_t m = mantissa | 0x800000u;
        m >>= (uint32_t)(-14 - exponent);
        return (uint16_t)(sign | (uint16_t)(m >> 13));
    } else {
        return (uint16_t)sign;
    }
}

// bf16 转换为 float
__device__ __forceinline__ float bf16_to_float(uint16_t b) {
    return bits_to_float((uint32_t)b << 16);
}

// float 转换为 bf16
__device__ __forceinline__ uint16_t float_to_bf16(float val) {
    const uint32_t bits32 = float_to_bits(val);
    const uint32_t rounding_bias = 0x00007FFFu + ((bits32 >> 16) & 1u);
    return (uint16_t)((bits32 + rounding_bias) >> 16);
}

} // namespace detail

// 设备端通用读取：T -> float
template <typename T>
__device__ __forceinline__ float to_float(const T &v) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t>) {
        return detail::fp16_to_float(v._v);
    } else if constexpr (std::is_same_v<T, llaisys::bf16_t>) {
        return detail::bf16_to_float(v._v);
    } else {
        return static_cast<float>(v);
    }
}

// 设备端通用写回：float -> T
template <typename T>
__device__ __forceinline__ T from_float(float v) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t>) {
        return llaisys::fp16_t{detail::float_to_fp16(v)};
    } else if constexpr (std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::bf16_t{detail::float_to_bf16(v)};
    } else {
        return static_cast<T>(v);
    }
}

} // namespace llaisys::ops::nvidia