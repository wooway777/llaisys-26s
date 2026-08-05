#include "argmax_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

#include <cstdint>

__global__ void argmax_kernel(int64_t *max_idx, void *max_val, const void *vals, llaisysDataType_t type, size_t numel) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    float best = llaisys::ops::moore::load_value(vals, 0, type);
    int64_t best_idx = 0;
    for (size_t i = 1; i < numel; ++i) {
        float value = llaisys::ops::moore::load_value(vals, i, type);
        if (value > best) {
            best = value;
            best_idx = static_cast<int64_t>(i);
        }
    }

    *max_idx = best_idx;
    llaisys::ops::moore::store_value(max_val, 0, best, type);
}

namespace llaisys::ops::moore {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16:
        argmax_kernel<<<1, 1>>>(reinterpret_cast<int64_t *>(max_idx), max_val, vals, type, numel);
        return launch_check();
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
