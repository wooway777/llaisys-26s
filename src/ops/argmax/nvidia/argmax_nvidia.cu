#include "argmax_nvidia.hpp"
#include "../../nvidia_common.cuh"

#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace llaisys::ops::nvidia {

namespace {

constexpr unsigned int kThreads = 256;

template <typename T>
__global__ void argmax_kernel(const T *vals, int64_t *max_idx, T *max_val, size_t numel) {
    __shared__ float s_max[kThreads];
    __shared__ size_t s_idx[kThreads];

    size_t tid = threadIdx.x;
    float local_max = -FLT_MAX;
    size_t local_idx = 0;
    for (size_t p = tid; p < numel; p += blockDim.x) {
        float v = Caster<T>::to(vals[p]);
        if (v > local_max) {
            local_max = v;
            local_idx = p;
        }
    }
    s_max[tid] = local_max;
    s_idx[tid] = local_idx;
    __syncthreads();

    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) {
                s_max[tid] = s_max[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *max_idx = static_cast<int64_t>(s_idx[0]);
        *max_val = Caster<T>::from(s_max[0]);
    }
}

}

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        argmax_kernel<<<1, kThreads>>>(reinterpret_cast<const float *>(vals),
                                       reinterpret_cast<int64_t *>(max_idx),
                                       reinterpret_cast<float *>(max_val), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        argmax_kernel<<<1, kThreads>>>(reinterpret_cast<const __nv_bfloat16 *>(vals),
                                       reinterpret_cast<int64_t *>(max_idx),
                                       reinterpret_cast<__nv_bfloat16 *>(max_val), numel);
        break;
    case LLAISYS_DTYPE_F16:
        argmax_kernel<<<1, kThreads>>>(reinterpret_cast<const __half *>(vals),
                                       reinterpret_cast<int64_t *>(max_idx),
                                       reinterpret_cast<__half *>(max_val), numel);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia argmax");
    }
}

}
