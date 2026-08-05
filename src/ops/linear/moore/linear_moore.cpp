#include "linear_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

__global__ void linear_kernel(void *out, const void *in, const void *weight, const void *bias, llaisysDataType_t type, size_t m, size_t n, size_t k) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * n;
    if (idx >= total) {
        return;
    }

    size_t row = idx / n;
    size_t col = idx % n;
    float acc = bias == nullptr ? 0.0f : llaisys::ops::moore::load_value(bias, col, type);
    for (size_t inner = 0; inner < k; ++inner) {
        float x = llaisys::ops::moore::load_value(in, row * k + inner, type);
        float w = llaisys::ops::moore::load_value(weight, col * k + inner, type);
        acc += x * w;
    }
    llaisys::ops::moore::store_value(out, idx, acc, type);
}

namespace llaisys::ops::moore {
void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t type, size_t m, size_t n, size_t k) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16: {
        constexpr int block = 256;
        size_t total = m * n;
        int grid = static_cast<int>((total + block - 1) / block);
        linear_kernel<<<grid, block>>>(out, in, weight, bias, type, m, n, k);
        return launch_check();
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
