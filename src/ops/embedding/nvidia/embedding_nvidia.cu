#include "embedding_nvidia.cuh"
#include "../../../utils.hpp"
#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void embedding_kernel(T *out, const int64_t *index, const T *weight,
                                  size_t idx_len, size_t embd_dim) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= idx_len) return;

    int64_t row = index[i];
    for (size_t j = 0; j < embd_dim; j++) {
        out[i * embd_dim + j] = weight[row * embd_dim + j];
    }
}

void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t type, size_t idx_len, size_t embd_dim) {
    const int threads = 256;
    const int blocks = (idx_len + threads - 1) / threads;

    switch (type) {
    case LLAISYS_DTYPE_F32:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                               reinterpret_cast<const int64_t *>(index),
                                               reinterpret_cast<const float *>(weight),
                                               idx_len, embd_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                               reinterpret_cast<const int64_t *>(index),
                                               reinterpret_cast<const llaisys::bf16_t *>(weight),
                                               idx_len, embd_dim);
        break;
    case LLAISYS_DTYPE_F16:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                               reinterpret_cast<const int64_t *>(index),
                                               reinterpret_cast<const llaisys::fp16_t *>(weight),
                                               idx_len, embd_dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
