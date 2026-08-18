#include "argmax_cpu.hpp"
#include "../../cpu_common.hpp"

namespace llaisys::ops::cpu {
namespace {

template <typename T>
void argmax_(int64_t *max_idx, std::byte *max_val, const std::byte *vals, size_t numel) {
    T *mv = reinterpret_cast<T *>(max_val);
    const T *v = reinterpret_cast<const T *>(vals);
    // 统一转 float 比较，规避 fp16/bf16 无比较运算符的问题
    *max_idx = 0;
    float max_v = toFloat(v[0]);
    for (size_t i = 1; i < numel; i++) {
        float f = toFloat(v[i]);
        if (f > max_v) { max_v = f; *max_idx = (int64_t)i; }
    }
    *mv = fromFloat<T>(max_v);
}

} // namespace

void argmax(int64_t *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t numel) {
    CPU_DISPATCH(type, argmax_, max_idx, max_val, vals, numel);
}

} // namespace llaisys::ops::cpu
