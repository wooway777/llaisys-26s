#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void embeddingKernel(T *out, const int64_t *indices, const T *weight,
                                size_t index_count, size_t embedding_dim,
                                size_t weight_rows) {
    const size_t offset = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t numel = index_count * embedding_dim;
    if (offset >= numel) {
        return;
    }
    const size_t output_row = offset / embedding_dim;
    const size_t column = offset % embedding_dim;
    const int64_t weight_row = indices[output_row];
    out[offset] = weight_row >= 0 && static_cast<size_t>(weight_row) < weight_rows
                    ? weight[static_cast<size_t>(weight_row) * embedding_dim + column]
                    : T{};
}

template <typename T>
void launchEmbedding(std::byte *out, const std::byte *index,
                     const std::byte *weight, size_t index_count,
                     size_t embedding_dim, size_t weight_rows,
                     llaisysStream_t stream) {
    const size_t numel = index_count * embedding_dim;
    embeddingKernel<<<gpuCeilDiv(numel, GPU_BLOCK_SIZE), GPU_BLOCK_SIZE, 0,
                      llaisys::device::nvidia::gpu::stream(stream)>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const int64_t *>(index),
        reinterpret_cast<const T *>(weight), index_count, embedding_dim, weight_rows);
}

void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t dtype, size_t index_count, size_t embedding_dim,
               size_t weight_rows, llaisysStream_t stream) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        launchEmbedding<float>(out, index, weight, index_count, embedding_dim, weight_rows, stream);
        break;
    case LLAISYS_DTYPE_F16:
        launchEmbedding<llaisys::fp16_t>(out, index, weight, index_count, embedding_dim, weight_rows, stream);
        break;
    case LLAISYS_DTYPE_BF16:
        launchEmbedding<llaisys::bf16_t>(out, index, weight, index_count, embedding_dim, weight_rows, stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    LLAISYS_GPU_KERNEL_CHECK();
}

} // namespace llaisys::ops::nvidia
