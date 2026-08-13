#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
// Computes Y = X * W^T + bias (bias optional, pass nullptr to skip).
//   X: [M, K], W: [N, K], bias: [N] (may be nullptr), Y: [M, N].
void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type,
            size_t M, size_t K, size_t N);
} // namespace llaisys::ops::cpu
