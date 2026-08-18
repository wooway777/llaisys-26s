#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
// CUDA 版 linear：out[m][n] = Σ_k in[m][k]*weight[n][k] + bias[n]（w 形状 (N,K)，即 X@W^T+b）
void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t type, size_t M, size_t K, size_t N, llaisysStream_t stream);
}
