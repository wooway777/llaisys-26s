#include "argmax_metax.hpp"

#include "../../metax/common.hpp"

#include <cstdint>

namespace llaisys::ops::metax {

__global__ void argmaxKernel(
    std::byte *max_idx,
    std::byte *max_val,
    const std::byte *vals,
    llaisysDataType_t dtype,
    size_t numel) {
    constexpr int BLOCK = 256;
    __shared__ float s_val[BLOCK];
    __shared__ int64_t s_idx[BLOCK];

    int tid = threadIdx.x;
    float best_val = -3.402823466e+38F;
    int64_t best_idx = 0;

    for (size_t i = tid; i < numel; i += BLOCK) {
        float v = loadScalar(vals, i, dtype);
        if (v > best_val ||
            (v == best_val && static_cast<int64_t>(i) < best_idx)) {
            best_val = v;
            best_idx = static_cast<int64_t>(i);
        }
    }

    s_val[tid] = best_val;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other_val = s_val[tid + stride];
            int64_t other_idx = s_idx[tid + stride];
            if (other_val > s_val[tid] ||
                (other_val == s_val[tid] && other_idx < s_idx[tid])) {
                s_val[tid] = other_val;
                s_idx[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        reinterpret_cast<int64_t *>(max_idx)[0] = s_idx[0];
        storeScalar(max_val, 0, dtype, s_val[0]);
    }
}

void argmax(
    std::byte *max_idx,
    std::byte *max_val,
    const std::byte *vals,
    llaisysDataType_t dtype,
    size_t numel,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    argmaxKernel<<<1, 256, 0, toMcStream(stream)>>>(
        max_idx, max_val, vals, dtype, numel);
    LLAISYS_MC_CHECK(mcGetLastError());
}

} // namespace llaisys::ops::metax
