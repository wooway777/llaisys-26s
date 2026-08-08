#include "argmax_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

#include <cuda_runtime.h>

#include <cfloat>

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 256;

// Single block of kThreads threads; the strided loop covers any numel, so the
// model's vocab-size logits (151k+) are handled without a second reduction stage.
template <typename T>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    __shared__ float s_max[kThreads];
    __shared__ size_t s_idx[kThreads];

    float local_max = -FLT_MAX;
    size_t local_idx = 0;
    for (size_t i = threadIdx.x; i < numel; i += blockDim.x) {
        const float v = llaisys::device::nvidia::to_float<T>(vals[i]);
        if (v > local_max) {
            local_max = v;
            local_idx = i;
        }
    }

    s_max[threadIdx.x] = local_max;
    s_idx[threadIdx.x] = local_idx;
    __syncthreads();

    for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_max[threadIdx.x + stride] > s_max[threadIdx.x]) {
                s_max[threadIdx.x] = s_max[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Matches the CPU kernel: strictly-greater comparison keeps the first
        // occurrence index on ties.
        max_idx[0] = static_cast<int64_t>(s_idx[0]);
        max_val[0] = llaisys::device::nvidia::from_float<T>(s_max[0]);
    }
}

template <typename T>
void launch_argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, size_t numel) {
    argmax_kernel<T><<<1, kThreads>>>(reinterpret_cast<int64_t *>(max_idx),
                                      reinterpret_cast<T *>(max_val),
                                      reinterpret_cast<const T *>(vals),
                                      numel);
    llaisys::device::nvidia::check_cuda_launch("argmax");
}
} // namespace

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t vals_dtype, size_t numel) {
    switch (vals_dtype) {
    case LLAISYS_DTYPE_F32:
        return launch_argmax<float>(max_idx, max_val, vals, numel);
    case LLAISYS_DTYPE_BF16:
        return launch_argmax<llaisys::bf16_t>(max_idx, max_val, vals, numel);
    case LLAISYS_DTYPE_F16:
        return launch_argmax<llaisys::fp16_t>(max_idx, max_val, vals, numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(vals_dtype);
    }
}

} // namespace llaisys::ops::nvidia
