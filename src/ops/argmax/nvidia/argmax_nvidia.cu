#include "argmax_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

#include <cstdint>

template <typename T>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t size) {
    int64_t best_idx = 0;
    float best_val = llaisys::ops::nvidia::to_float(vals[0]);

    for (size_t i = 1; i < size; ++i) {
        float current = llaisys::ops::nvidia::to_float(vals[i]);
        if (current > best_val) {
            best_val = current;
            best_idx = static_cast<int64_t>(i);
        }
    }

    max_idx[0] = best_idx;
    max_val[0] = llaisys::ops::nvidia::from_float<T>(best_val);
}

template <typename T>
void launch_argmax(int64_t *max_idx, T *max_val, const T *vals, size_t size) {
    argmax_kernel<<<1, 1>>>(max_idx, max_val, vals, size);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_argmax(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<float *>(max_val), reinterpret_cast<const float *>(vals), size);
    case LLAISYS_DTYPE_F16:
        return launch_argmax(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<__half *>(max_val), reinterpret_cast<const __half *>(vals), size);
    case LLAISYS_DTYPE_BF16:
        return launch_argmax(reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<__nv_bfloat16 *>(max_val), reinterpret_cast<const __nv_bfloat16 *>(vals), size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
