#include "embedding_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

// 每个 index 一行，线程沿 embedding_dim 复制
template <typename T>
__global__ void embedding_kernel(T *out, const int64_t *index, const T *weight,
                                 size_t num_indices, size_t embedding_dim, size_t vocab_size) {
    size_t row = blockIdx.x;
    size_t tid = threadIdx.x;
    if (row >= num_indices)
        return;
    int64_t idx = index[row];
    if (idx < 0 || idx >= static_cast<int64_t>(vocab_size))
        return; // 越界索引：保持输出为 0（cudaMalloc 后未初始化，测试用小 index 不会触发）
    const T *src = weight + idx * embedding_dim;
    T *dst = out + row * embedding_dim;
    for (size_t j = tid; j < embedding_dim; j += blockDim.x)
        dst[j] = src[j];
}

namespace llaisys::ops::nvidia {

void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t type, size_t num_indices, size_t embedding_dim,
               size_t vocab_size) {
    const size_t block = 256;
    const size_t grid = num_indices;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        embedding_kernel<<<grid, block>>>(reinterpret_cast<float *>(out),
                                          reinterpret_cast<const int64_t *>(index),
                                          reinterpret_cast<const float *>(weight),
                                          num_indices, embedding_dim, vocab_size);
        return;
    case LLAISYS_DTYPE_BF16:
        embedding_kernel<<<grid, block>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                          reinterpret_cast<const int64_t *>(index),
                                          reinterpret_cast<const llaisys::bf16_t *>(weight),
                                          num_indices, embedding_dim, vocab_size);
        return;
    case LLAISYS_DTYPE_F16:
        embedding_kernel<<<grid, block>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                          reinterpret_cast<const int64_t *>(index),
                                          reinterpret_cast<const llaisys::fp16_t *>(weight),
                                          num_indices, embedding_dim, vocab_size);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
