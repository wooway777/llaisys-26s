#include "argmax_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

namespace llaisys::ops::nvidia {

// 单 Block + 共享内存树形归约实现 argmax
template <typename T>
__global__ void argmax_kernel(int64_t *idx_out, T *val_out, const T *vals, size_t n) {
    extern __shared__ char smem[];
    int64_t *s_idx = reinterpret_cast<int64_t *>(smem);
    float *s_val = reinterpret_cast<float *>(smem + blockDim.x * sizeof(int64_t));

    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;

    int64_t local_idx = -1;
    float local_val = -FLT_MAX;
    for (; i < n; i += stride) {
        const float v = to_float(vals[i]);
        if (local_idx < 0 || v > local_val) {
            local_val = v;
            local_idx = static_cast<int64_t>(i);
        }
    }

    s_idx[threadIdx.x] = local_idx;
    s_val[threadIdx.x] = local_val;
    __syncthreads();

    // 树形归约，严格 '>' 保持索引更小一方
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + s];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        if (s_idx[0] >= 0) {
            *idx_out = s_idx[0];
            *val_out = vals[s_idx[0]]; // 写回原始 T 数据，保持全零精度损失
        } else {
            *idx_out = 0;
        }
    }
}

void argmax(std::byte *max_idx_out, std::byte *max_val_out, const std::byte *vals,
            llaisysDataType_t dtype, size_t numel) {
    const size_t threads = 256;
    const size_t smem_bytes = threads * sizeof(int64_t) + threads * sizeof(float);
    int64_t *idx_ptr = reinterpret_cast<int64_t *>(max_idx_out);

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        argmax_kernel<<<dim3(1), dim3(threads), smem_bytes>>>(
            idx_ptr,
            reinterpret_cast<float *>(max_val_out),
            reinterpret_cast<const float *>(vals), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        argmax_kernel<<<dim3(1), dim3(threads), smem_bytes>>>(
            idx_ptr,
            reinterpret_cast<llaisys::bf16_t *>(max_val_out),
            reinterpret_cast<const llaisys::bf16_t *>(vals), numel);
        break;
    case LLAISYS_DTYPE_F16:
        argmax_kernel<<<dim3(1), dim3(threads), smem_bytes>>>(
            idx_ptr,
            reinterpret_cast<llaisys::fp16_t *>(max_val_out),
            reinterpret_cast<const llaisys::fp16_t *>(vals), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia