#include "rms_norm_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

#include <cmath>

__global__ void rms_norm_kernel(void *out, const void *in, const void *weight, llaisysDataType_t type, size_t rows, size_t cols, float eps) {
    size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    float sum = 0.0f;
    for (size_t col = 0; col < cols; ++col) {
        float x = llaisys::ops::moore::load_value(in, row * cols + col, type);
        sum += x * x;
    }
    float scale = rsqrtf(sum / static_cast<float>(cols) + eps);

    for (size_t col = threadIdx.x; col < cols; col += blockDim.x) {
        float x = llaisys::ops::moore::load_value(in, row * cols + col, type);
        float w = llaisys::ops::moore::load_value(weight, col, type);
        llaisys::ops::moore::store_value(out, row * cols + col, x * scale * w, type);
    }
}

namespace llaisys::ops::moore {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t rows, size_t cols, float eps) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<<<static_cast<int>(rows), 256>>>(out, in, weight, type, rows, cols, eps);
        return launch_check();
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
