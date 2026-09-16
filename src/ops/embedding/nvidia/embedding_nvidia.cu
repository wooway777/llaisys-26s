#include "embedding_nvidia.cuh"

#include "../../nvidia_common.cuh"

#include <cstdint>

// One block per index row; threads cooperate to copy one weight row.
__global__ void embedding_kernel(uint8_t *out, const int64_t *index, const uint8_t *weight,
                                 size_t num_index, size_t row_bytes) {
    const size_t i = blockIdx.x;
    if (i >= num_index) {
        return;
    }
    const size_t src_row = static_cast<size_t>(index[i]);
    uint8_t *dst = out + i * row_bytes;
    const uint8_t *src = weight + src_row * row_bytes;
    for (size_t b = threadIdx.x; b < row_bytes; b += blockDim.x) {
        dst[b] = src[b];
    }
}

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t dtype, size_t num_index, size_t dim) {
    const size_t row_bytes = dim * utils::dsize(dtype);
    const int block = 256;
    embedding_kernel<<<static_cast<unsigned int>(num_index), block>>>(
        reinterpret_cast<uint8_t *>(out), reinterpret_cast<const int64_t *>(index),
        reinterpret_cast<const uint8_t *>(weight), num_index, row_bytes);
}
} // namespace llaisys::ops::nvidia
