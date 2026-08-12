#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
// CUDA 版 add：c = a + b（逐元素）
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel, llaisysStream_t stream);
}
