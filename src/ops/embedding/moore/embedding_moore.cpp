#include "embedding_moore.hpp"

#include "../../moore_common.muh"
#include "../../../utils.hpp"

#include <cstdint>

__global__ void embedding_kernel(void *out, const int64_t *index, const void *weight, llaisysDataType_t type, size_t num_indices, size_t hidden_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = num_indices * hidden_size;
    if (idx >= total) {
        return;
    }

    size_t row = idx / hidden_size;
    size_t col = idx % hidden_size;
    size_t weight_row = static_cast<size_t>(index[row]);
    float value = llaisys::ops::moore::load_value(weight, weight_row * hidden_size + col, type);
    llaisys::ops::moore::store_value(out, idx, value, type);
}

namespace llaisys::ops::moore {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t num_indices, size_t hidden_size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16: {
        constexpr int block = 256;
        size_t total = num_indices * hidden_size;
        int grid = static_cast<int>((total + block - 1) / block);
        embedding_kernel<<<grid, block>>>(out, reinterpret_cast<const int64_t *>(index), weight, type, num_indices, hidden_size);
        return launch_check();
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::moore
