#include "embedding_nvidia.cuh"
#include "../../nvidia_common.cuh"

namespace {
template <typename T>
__global__ void embeddingKernel(T *out, const int64_t *index, const T *weight, size_t size, size_t weight_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = size * weight_size;
    if (idx < total) {
        size_t token = idx / weight_size;
        size_t col = idx % weight_size;
        out[idx] = weight[static_cast<size_t>(index[token]) * weight_size + col];
    }
}

template <typename T>
void launch(T *out, const std::byte *index, const T *weight, size_t size, size_t weight_size) {
    int block = 256;
    size_t total = size * weight_size;
    embeddingKernel<<<llaisys::ops::nvidia::gridSize(total, block), block>>>(out, reinterpret_cast<const int64_t *>(index), weight, size, weight_size);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}
} // namespace

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t size, size_t weight_size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch(reinterpret_cast<float *>(out), index, reinterpret_cast<const float *>(weight), size, weight_size);
    case LLAISYS_DTYPE_F16:
        return launch(reinterpret_cast<llaisys::fp16_t *>(out), index, reinterpret_cast<const llaisys::fp16_t *>(weight), size, weight_size);
    case LLAISYS_DTYPE_BF16:
        return launch(reinterpret_cast<llaisys::bf16_t *>(out), index, reinterpret_cast<const llaisys::bf16_t *>(weight), size, weight_size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
