#include "embedding_nvidia.hpp"
#include "../../nvidia_common.cuh"

#include <cstdint>
#include <stdexcept>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void embedding_kernel(const int64_t *index, const T *weight, T *out, size_t numel, size_t num_embeddings, size_t embedding_dim) {
    size_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < numel) {
        size_t i = p / embedding_dim;
        size_t j = p % embedding_dim;
        int64_t idx = index[i];
        if (idx >= 0 && idx < static_cast<int64_t>(num_embeddings)) {
            out[p] = weight[idx * embedding_dim + j];
        }
    }
}

void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t num_indices, size_t num_embeddings, size_t embedding_dim) {
    const size_t numel = num_indices * embedding_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((numel + threads - 1) / threads);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<const int64_t *>(index),
                                              reinterpret_cast<const float *>(weight),
                                              reinterpret_cast<float *>(out), numel, num_embeddings, embedding_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<const int64_t *>(index),
                                              reinterpret_cast<const __nv_bfloat16 *>(weight),
                                              reinterpret_cast<__nv_bfloat16 *>(out), numel, num_embeddings, embedding_dim);
        break;
    case LLAISYS_DTYPE_F16:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<const int64_t *>(index),
                                              reinterpret_cast<const __half *>(weight),
                                              reinterpret_cast<__half *>(out), numel, num_embeddings, embedding_dim);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia embedding");
    }
}

}
