#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
// CUDA 版 rope：把 head_dim 分成前后两半，按位置 s 和维度 i 旋转
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta, llaisysStream_t stream);
}
