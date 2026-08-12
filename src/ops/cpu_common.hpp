#pragma once
// 作业2 CPU 算子公共工具：统一低精度换算 + 类型分发，避免每个算子重复写 switch。
#include "llaisys.h"
#include "../utils.hpp"

namespace llaisys::ops::cpu {

// 低精度(fp16/bf16)与 float 互转；f32 走原样返回，无额外开销
template <typename T>
inline float toFloat(const T &v) {
    return utils::cast<float>(v);
}

template <typename T>
inline T fromFloat(float v) {
    return utils::cast<T>(v);
}

} // namespace llaisys::ops::cpu

// 类型分发宏：按 dtype 实例化模板核函数 KERNEL<T>，一次性覆盖 f32/bf16/f16。
// 用法：CPU_DISPATCH(dtype, my_kernel, 参数...);  （核函数内部自行把 std::byte* reinterpret 成 T*）
#define CPU_DISPATCH(TYPE, KERNEL, ...)              \
    switch (TYPE) {                                  \
    case LLAISYS_DTYPE_F32:                          \
        return KERNEL<float>(__VA_ARGS__);           \
    case LLAISYS_DTYPE_BF16:                         \
        return KERNEL<llaisys::bf16_t>(__VA_ARGS__); \
    case LLAISYS_DTYPE_F16:                          \
        return KERNEL<llaisys::fp16_t>(__VA_ARGS__); \
    default:                                         \
        EXCEPTION_UNSUPPORTED_DATATYPE(TYPE);        \
    }
