#include "argmax_nvidia.hpp"

#include "../../../device/nvidia/cuda_check.hpp"
#include "../../../utils.hpp"
#include "../../nvidia/nvidia_common.cuh"

#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t outer, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outer) {
        return;
    }
    const T *row = vals + i * n;
    size_t idx = 0;
    float best = to_f32(row[0]);
    for (size_t j = 1; j < n; j++) {
        float v = to_f32(row[j]);
        if (v > best) {
            best = v;
            idx = j;
        }
    }
    max_idx[i] = static_cast<int64_t>(idx);
    max_val[i] = row[idx];
}

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t vals_type, size_t outer, size_t n) {
    int64_t *idx_ptr = reinterpret_cast<int64_t *>(max_idx);
    const int threads = 256;
    const int blocks = (outer + threads - 1) / threads;
    switch (vals_type) {
    case LLAISYS_DTYPE_F32:
        argmax_kernel<<<blocks, threads>>>(idx_ptr, reinterpret_cast<float *>(max_val),
                                           reinterpret_cast<const float *>(vals), outer, n);
        break;
    case LLAISYS_DTYPE_BF16:
        argmax_kernel<<<blocks, threads>>>(idx_ptr, reinterpret_cast<llaisys::bf16_t *>(max_val),
                                           reinterpret_cast<const llaisys::bf16_t *>(vals), outer, n);
        break;
    case LLAISYS_DTYPE_F16:
        argmax_kernel<<<blocks, threads>>>(idx_ptr, reinterpret_cast<llaisys::fp16_t *>(max_val),
                                           reinterpret_cast<const llaisys::fp16_t *>(vals), outer, n);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(vals_type);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(0));
}

} // namespace llaisys::ops::nvidia
