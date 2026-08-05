#include "swiglu_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

#include <cmath>

__global__ void swiglu_kernel(void *out, const void *gate, const void *up, llaisysDataType_t type, size_t numel) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) {
        return;
    }
    float gate_value = llaisys::ops::moore::load_value(gate, idx, type);
    float up_value = llaisys::ops::moore::load_value(up, idx, type);
    float silu = gate_value / (1.0f + expf(-gate_value));
    llaisys::ops::moore::store_value(out, idx, up_value * silu, type);
}

namespace llaisys::ops::moore {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16: {
        constexpr int block = 256;
        int grid = static_cast<int>((numel + block - 1) / block);
        swiglu_kernel<<<grid, block>>>(out, gate, up, type, numel);
        return launch_check();
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
