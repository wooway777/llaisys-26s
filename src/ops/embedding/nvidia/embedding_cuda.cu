#include "embedding_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

#include <cuda_runtime.h>

#include <vector>

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 256;

// embedding copies whole rows verbatim, so it is dtype-agnostic: one byte copy
// kernel covers f16 / bf16 / f32 alike.
__global__ void embedding_kernel(std::byte *out, const int64_t *index, const std::byte *weight,
                                 size_t index_count, size_t embedding_dim, size_t element_size) {
    const size_t total = index_count * embedding_dim;
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const size_t row = i / embedding_dim;
        const size_t col = i % embedding_dim;
        const size_t row_bytes = embedding_dim * element_size;
        std::byte *dst = out + i * element_size;
        const std::byte *src = weight + static_cast<size_t>(index[row]) * row_bytes + col * element_size;
        for (size_t b = 0; b < element_size; b++) {
            dst[b] = src[b];
        }
    }
}
} // namespace

void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               size_t index_count, size_t vocab_size, size_t embedding_dim,
               size_t element_size) {
    // The CPU kernel validates every index on the host; mirror that check before
    // launching a kernel that would otherwise read out of bounds on the device.
    std::vector<int64_t> host_index(index_count);
    cudaMemcpy(host_index.data(), index, index_count * sizeof(int64_t), cudaMemcpyDeviceToHost);
    for (size_t row = 0; row < index_count; row++) {
        CHECK_ARGUMENT(host_index[row] >= 0 && static_cast<size_t>(host_index[row]) < vocab_size,
                       "embedding: index out of range");
    }

    const size_t total = index_count * embedding_dim;
    const size_t blocks = (total + kThreads - 1) / kThreads;
    embedding_kernel<<<blocks, kThreads>>>(reinterpret_cast<std::byte *>(out),
                                           reinterpret_cast<const int64_t *>(index),
                                           reinterpret_cast<const std::byte *>(weight),
                                           index_count, embedding_dim, element_size);
    llaisys::device::nvidia::check_cuda_launch("embedding");
}

} // namespace llaisys::ops::nvidia
