#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <cstdint>

template <typename T>
void argmax_(  // 真正执行算法的泛型实现
  int64_t *max_idx,
  T *max_val,
  const T *vals,
  size_t numel) {
  float best_value = llaisys::utils::cast<float>(vals[0]);
  size_t best_index = 0;
  for (size_t i = 1; i < numel; i++) {
    const float value = llaisys::utils::cast<float>(vals[i]);
    if (value > best_value) {
      best_value = value;
      best_index = i;
    }
  }
  max_idx[0] = static_cast<int64_t>(best_index);
  max_val[0] = llaisys::utils::cast<T>(best_value);
}

namespace llaisys::ops::cpu {
void argmax(  // 运行时类型分发器
  std::byte *max_idx,
  std::byte *max_val,
  const std::byte *vals,
  llaisysDataType_t dtype,
  size_t numel) {
  auto *idx = reinterpret_cast<int64_t *>(max_idx);
  switch (dtype) {
    case LLAISYS_DTYPE_F32:
      return argmax_(
        idx,
        reinterpret_cast<float *>(max_val),
        reinterpret_cast<const float *>(vals),
        numel);
    case LLAISYS_DTYPE_F16:
      return argmax_(
        idx,
        reinterpret_cast<llaisys::fp16_t *>(max_val),
        reinterpret_cast<const llaisys::fp16_t *>(vals),
        numel);
    case LLAISYS_DTYPE_BF16:
      return argmax_(
        idx,
        reinterpret_cast<llaisys::bf16_t *>(max_val),
        reinterpret_cast<const llaisys::bf16_t *>(vals),
        numel);
    default:
      EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
  }
}
} // namespace llaisys::ops::cpu
