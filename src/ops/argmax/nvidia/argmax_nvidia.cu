#include "argmax_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cfloat>

template <typename T>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    // Simple single-block reduction for argmax
    // For production, this should use a proper parallel reduction
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float best_val = llaisys::utils::cast<float>(vals[0]);
        int64_t best_idx = 0;
        for (size_t i = 1; i < numel; i++) {
            float val = llaisys::utils::cast<float>(vals[i]);
            if (val > best_val) {
                best_val = val;
                best_idx = static_cast<int64_t>(i);
            }
        }
        max_idx[0] = best_idx;
        max_val[0] = vals[best_idx];
    }
}

namespace llaisys::ops::nvidia {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t idx_type, llaisysDataType_t val_type, size_t numel) {
    auto *idx_ptr = reinterpret_cast<int64_t *>(max_idx);

    switch (val_type) {
    case LLAISYS_DTYPE_F32:
        argmax_kernel<<<1, 1>>>(idx_ptr, reinterpret_cast<float *>(max_val),
                               reinterpret_cast<const float *>(vals), numel);
        break;
    case LLAISYS_DTYPE_F16:
        argmax_kernel<<<1, 1>>>(idx_ptr, reinterpret_cast<fp16_t *>(max_val),
                               reinterpret_cast<const fp16_t *>(vals), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        argmax_kernel<<<1, 1>>>(idx_ptr, reinterpret_cast<bf16_t *>(max_val),
                               reinterpret_cast<const bf16_t *>(vals), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(val_type);
    }
}
} // namespace llaisys::ops::nvidia
