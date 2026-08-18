#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
// Per-row RMS normalization: Y = W * X / sqrt(mean(X^2) + eps).
//   X: [rows, d], W: [d], Y: [rows, d].
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t type, size_t rows, size_t d, float eps);
} // namespace llaisys::ops::cpu
