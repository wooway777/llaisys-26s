#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
// CUDA 版 embedding：out[i] = weight[idx[i]]，查表行拷贝
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t M, size_t D, llaisysStream_t stream);
}
