#include "argmax_nvidia.cuh"

#include "../../nvidia_common.cuh"

#include <cstdint>

// Single-block argmax: strided partial scan + shared-memory pairwise reduction.
// Ties resolve to the smallest index, matching torch.max.
template <typename T>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    __shared__ float s_val[256];
    __shared__ int64_t s_idx[256];

    const unsigned int tid = threadIdx.x;
    float best = -INFINITY;
    int64_t best_idx = 0;
    for (size_t i = tid; i < numel; i += blockDim.x) {
        const float v = llaisys::ops::nvidia::to_f32(vals[i]);
        if (v > best) {
            best = v;
            best_idx = static_cast<int64_t>(i);
        }
    }
    s_val[tid] = best;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float other = s_val[tid + stride];
            const int64_t other_idx = s_idx[tid + stride];
            if (other > s_val[tid] || (other == s_val[tid] && other_idx < s_idx[tid])) {
                s_val[tid] = other;
                s_idx[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        max_idx[0] = s_idx[0];
        max_val[0] = llaisys::ops::nvidia::from_f32<T>(s_val[0]);
    }
}

namespace llaisys::ops::nvidia {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t dtype, size_t numel) {
    const int block = 256;
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        argmax_kernel<float><<<1, block>>>(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<float *>(max_val),
                                           reinterpret_cast<const float *>(vals), numel);
        return;
    case LLAISYS_DTYPE_F16:
        argmax_kernel<fp16_t><<<1, block>>>(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<fp16_t *>(max_val),
                                            reinterpret_cast<const fp16_t *>(vals), numel);
        return;
    case LLAISYS_DTYPE_BF16:
        argmax_kernel<bf16_t><<<1, block>>>(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<bf16_t *>(max_val),
                                            reinterpret_cast<const bf16_t *>(vals), numel);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
