#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
// CUDA 版 argmax：找出最大值的下标(写到 max_idx)与数值(写到 max_val)
void argmax(int64_t *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t numel, llaisysStream_t stream);
}
