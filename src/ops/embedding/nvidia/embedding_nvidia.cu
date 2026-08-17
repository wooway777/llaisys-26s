#include "embedding_nvidia.hpp"

#include "../../../device/nvidia/nvidia_common.cuh"

#include "../../../utils.hpp"

#define EMBEDDING_BLOCK_SIZE 256

// Dtype-agnostic byte-wise row gather: out[i, :] = weight[index[i], :].
__global__ void embeddingKernel(char *out, const long long *index, const char *weight, size_t idx_numel,
                                size_t hidden_bytes) {
    size_t pos = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = idx_numel * hidden_bytes;
    if (pos >= total) {
        return;
    }
    size_t row = pos / hidden_bytes;
    size_t col = pos - row * hidden_bytes;
    out[pos] = weight[(size_t)index[row] * hidden_bytes + col];
}

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type,
               size_t idx_numel, size_t hidden) {
    size_t hidden_bytes = hidden * llaisys::utils::dsize(type);
    size_t total = idx_numel * hidden_bytes;
    dim3 blockDim(EMBEDDING_BLOCK_SIZE);
    dim3 gridDim((total + blockDim.x - 1) / blockDim.x);
    embeddingKernel<<<gridDim, blockDim>>>(reinterpret_cast<char *>(out), reinterpret_cast<const long long *>(index),
                                           reinterpret_cast<const char *>(weight), idx_numel, hidden_bytes);
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
}
} // namespace llaisys::ops::nvidia
