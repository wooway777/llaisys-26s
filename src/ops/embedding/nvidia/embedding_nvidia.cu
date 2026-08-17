#include "embedding_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>

template <typename T>
__global__ void embedding_kernel(T *out, const int64_t *index, const T *weight,
                                 size_t idx_len, size_t weight_cols) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < idx_len) {
        int64_t row = index[i];
        const T *src_row = weight + row * weight_cols;
        T *dst_row = out + i * weight_cols;
        for (size_t j = 0; j < weight_cols; j++) {
            dst_row[j] = src_row[j];
        }
    }
}

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t idx_type, llaisysDataType_t weight_type,
               size_t idx_len, size_t weight_cols) {
    const auto *idx_ptr = reinterpret_cast<const int64_t *>(index);
    int block_size = 256;
    int grid_size = (idx_len + block_size - 1) / block_size;

    switch (weight_type) {
    case LLAISYS_DTYPE_F32:
        embedding_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float *>(out), idx_ptr,
            reinterpret_cast<const float *>(weight), idx_len, weight_cols);
        break;
    case LLAISYS_DTYPE_F16:
        embedding_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<fp16_t *>(out), idx_ptr,
            reinterpret_cast<const fp16_t *>(weight), idx_len, weight_cols);
        break;
    case LLAISYS_DTYPE_BF16:
        embedding_kernel<<<grid_size, block_size>>>(
            reinterpret_cast<bf16_t *>(out), idx_ptr,
            reinterpret_cast<const bf16_t *>(weight), idx_len, weight_cols);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(weight_type);
    }
}
} // namespace llaisys::ops::nvidia
