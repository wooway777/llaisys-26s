#include "add_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

__global__ void add_kernel(void *c, const void *a, const void *b, llaisysDataType_t type, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }
    float av = llaisys::ops::moore::load_value(a, idx, type);
    float bv = llaisys::ops::moore::load_value(b, idx, type);
    llaisys::ops::moore::store_value(c, idx, av + bv, type);
}

namespace llaisys::ops::moore {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16: {
        constexpr int block = 256;
        int grid = static_cast<int>((numel + block - 1) / block);
        add_kernel<<<grid, block>>>(c, a, b, type, numel);
        return launch_check();
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
