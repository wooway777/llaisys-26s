#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
// CUDA 版 swiglu：out = up * gate * sigmoid(gate)（逐元素）
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel, llaisysStream_t stream);
}
