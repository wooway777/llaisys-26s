#include "embedding_nvidia.hpp"

#include "../../nvidia_common.cuh"
#include "../../../utils.hpp"

#include <cstdint>

template <typename T>
__global__ void embedding_kernel(T *out, const int64_t *index, const T *weight, size_t index_len, size_t hidden_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = index_len * hidden_size;
    if (idx >= total) {
        return;
    }

    size_t row = idx / hidden_size;
    size_t col = idx % hidden_size;
    size_t weight_row = static_cast<size_t>(index[row]);
    out[idx] = weight[weight_row * hidden_size + col];
}

template <typename T>
void launch_embedding(T *out, const int64_t *index, const T *weight, size_t index_len, size_t hidden_size) {
    constexpr int block = 256;
    size_t total = index_len * hidden_size;
    int grid = static_cast<int>((total + block - 1) / block);
    embedding_kernel<<<grid, block>>>(out, index, weight, index_len, hidden_size);
    llaisys::ops::nvidia::launch_check();
}

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t index_len, size_t hidden_size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch_embedding(reinterpret_cast<float *>(out), reinterpret_cast<const int64_t *>(index), reinterpret_cast<const float *>(weight), index_len, hidden_size);
    case LLAISYS_DTYPE_F16:
        return launch_embedding(reinterpret_cast<__half *>(out), reinterpret_cast<const int64_t *>(index), reinterpret_cast<const __half *>(weight), index_len, hidden_size);
    case LLAISYS_DTYPE_BF16:
        return launch_embedding(reinterpret_cast<__nv_bfloat16 *>(out), reinterpret_cast<const int64_t *>(index), reinterpret_cast<const __nv_bfloat16 *>(weight), index_len, hidden_size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
