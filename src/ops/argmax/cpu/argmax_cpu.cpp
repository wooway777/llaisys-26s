// ============ CPU argmax 实现：两阶段分发（第二层） ============
// 本文件负责 dtype 分发：运行时 switch(dtype) 选具体类型 T，调用编译期模板 argmax_<T>
// 模板内部还有第三层分支（编译期 if constexpr）处理低精度比较——见下方注释
//
// 三层分发全景（以 argmax 为例）：
//   1. op.cpp      运行时  按 deviceType 选后端           → cpu::argmax(...)
//   2. argmax_cpu  运行时  switch(dtype) 选 T            → argmax_<T>(...)
//   3. argmax_<T>  编译期  if constexpr 区分 f32/低精度   → 是否走 cast<float>

#include "../../../utils.hpp"

#include <cstdint>

// ============ 模板：单类型 argmax（编译期生成） ============
// T = float / bf16_t / fp16_t 之一，编译器为每种 T 生成一份独立代码
template <typename T>
void argmax_(int64_t *idx_out, T *val_out, const T *vals, size_t n) {
    // 空数组兜底：numel==0 时不应发生（测试不会触发），但避免 UB
    if (n == 0) {
        *idx_out = 0;
        return;
    }

    int64_t best_idx = 0;
    T best_val = vals[0];          // 保留原始低精度值，写回时零精度损失
    float best_f = llaisys::utils::cast<float>(vals[0]);  // 比较专用：升 float 域统一比较

    for (size_t i = 1; i < n; i++) {
        // ---- 第三层分支（编译期）：低精度 vs f32 ----
        // fp16_t/bf16_t 是纯结构体，没有 operator>，必须 cast<float> 比较；
        // f32 有原生 >，直接比即可。if constexpr 在编译期展开，运行时零开销。
        if constexpr (std::is_same_v<T, llaisys::bf16_t> || std::is_same_v<T, llaisys::fp16_t>) {
            float cur = llaisys::utils::cast<float>(vals[i]);
            if (cur > best_f) {
                best_f = cur;
                best_idx = static_cast<int64_t>(i);
                best_val = vals[i];   // 原样保留低精度值（不转 float），写回时零损失
            }
        } else {
            // T = float：原生比较
            if (vals[i] > best_val) {
                best_val = vals[i];
                best_idx = static_cast<int64_t>(i);
            }
        }
    }

    *idx_out = best_idx;
    *val_out = best_val;            // 关键：写回原始 T 类型值，不是 best_f
                                    // bf16/fp16 路径若写 cast<T>(best_f) 会引入额外精度误差，
                                    // strict=True 测试（torch.equal）会挂——所以必须保留 best_val
}

namespace llaisys::ops::cpu {
// ============ 第二层分发：运行时 switch(dtype) → 模板实例 ============
// 把 std::byte* 通过 reinterpret_cast 恢复成具体类型指针，交给 argmax_<T>
// max_idx_out 恒为 int64_t*（dtype 与 vals 无关）；max_val_out 按 vals dtype 解释
void argmax(std::byte *max_idx_out, std::byte *max_val_out, const std::byte *vals,
            llaisysDataType_t dtype, size_t numel) {
    int64_t *idx_ptr = reinterpret_cast<int64_t *>(max_idx_out);

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return argmax_(idx_ptr,
                       reinterpret_cast<float *>(max_val_out),
                       reinterpret_cast<const float *>(vals),
                       numel);
    case LLAISYS_DTYPE_BF16:
        return argmax_(idx_ptr,
                       reinterpret_cast<llaisys::bf16_t *>(max_val_out),
                       reinterpret_cast<const llaisys::bf16_t *>(vals),
                       numel);
    case LLAISYS_DTYPE_F16:
        return argmax_(idx_ptr,
                       reinterpret_cast<llaisys::fp16_t *>(max_val_out),
                       reinterpret_cast<const llaisys::fp16_t *>(vals),
                       numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu