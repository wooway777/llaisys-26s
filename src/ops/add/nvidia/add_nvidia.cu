#include "add_nvidia.cuh"
#include "../../nvidia_common.cuh"

namespace {
template <typename T>
__global__ void addKernel(T *c, const T *a, const T *b, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = llaisys::ops::nvidia::toFloat(a[idx]) + llaisys::ops::nvidia::toFloat(b[idx]);
        c[idx] = llaisys::ops::nvidia::fromFloat<T>(val);
    }
}

template <typename T>
void launch(T *c, const T *a, const T *b, size_t size) {
    int block = 256;
    addKernel<<<llaisys::ops::nvidia::gridSize(size, block), block>>>(c, a, b, size);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}
} // namespace

namespace llaisys::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch(reinterpret_cast<float *>(c), reinterpret_cast<const float *>(a), reinterpret_cast<const float *>(b), size);
    case LLAISYS_DTYPE_F16:
        return launch(reinterpret_cast<llaisys::fp16_t *>(c), reinterpret_cast<const llaisys::fp16_t *>(a), reinterpret_cast<const llaisys::fp16_t *>(b), size);
    case LLAISYS_DTYPE_BF16:
        return launch(reinterpret_cast<llaisys::bf16_t *>(c), reinterpret_cast<const llaisys::bf16_t *>(a), reinterpret_cast<const llaisys::bf16_t *>(b), size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
