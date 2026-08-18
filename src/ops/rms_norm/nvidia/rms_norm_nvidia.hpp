#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
// CUDA 版 rms_norm：out = x * w * rsqrt(mean(x^2)+eps)，逐行归一化
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t rows, size_t cols, float eps, llaisysStream_t stream);
}
