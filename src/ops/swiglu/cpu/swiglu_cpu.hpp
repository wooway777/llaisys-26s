#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
// SwiGLU: out = up * silu(gate), where silu(x) = x / (1 + exp(-x)).
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t type, size_t numel);
} // namespace llaisys::ops::cpu
