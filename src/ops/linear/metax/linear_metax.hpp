#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::metax {

void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t type,
    size_t batch_size,
    size_t in_features,
    size_t out_features);

// 融合多投影线性: 多个共享同一输入的 linear 在单个 kernel 内按 block 分段并行执行,
// 避免逐个 launch 造成的串行执行(如 attention 的 q/k/v 投影、MLP 的 gate/up 投影)。
// outs/weights/biases/out_features 为 n_proj(2 或 3) 个元素; bias 可为 nullptr。
void linear_fused(
    std::byte *const *outs,
    const std::byte *in,
    const std::byte *const *weights,
    const std::byte *const *biases,
    const size_t *out_features,
    size_t n_proj,
    llaisysDataType_t type,
    size_t in_features);

} // namespace llaisys::ops::metax
