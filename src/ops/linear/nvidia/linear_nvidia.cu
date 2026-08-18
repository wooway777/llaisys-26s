#include "linear_nvidia.cuh"
#include "../../nvidia_common.cuh"

namespace {
template <typename T>
__global__ void linearKernel(T *out, const T *in, const T *weight, const T *bias, size_t shape_A, size_t shape_B, size_t shape_C) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = shape_A * shape_B;
    if (idx < total) {
        size_t row = idx / shape_B;
        size_t col = idx % shape_B;
        float acc = bias == nullptr ? 0.0f : llaisys::ops::nvidia::toFloat(bias[col]);
        for (size_t k = 0; k < shape_C; ++k) {
            acc += llaisys::ops::nvidia::toFloat(in[row * shape_C + k]) *
                   llaisys::ops::nvidia::toFloat(weight[col * shape_C + k]);
        }
        out[idx] = llaisys::ops::nvidia::fromFloat<T>(acc);
    }
}

template <typename T>
void launch(T *out, const T *in, const T *weight, const std::byte *bias, size_t shape_A, size_t shape_B, size_t shape_C) {
    int block = 256;
    size_t total = shape_A * shape_B;
    linearKernel<<<llaisys::ops::nvidia::gridSize(total, block), block>>>(out, in, weight, reinterpret_cast<const T *>(bias), shape_A, shape_B, shape_C);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}
} // namespace

namespace llaisys::ops::nvidia {
void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias, llaisysDataType_t dtype, size_t shape_A, size_t shape_B, size_t shape_C) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return launch(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const float *>(weight), bias, shape_A, shape_B, shape_C);
    case LLAISYS_DTYPE_F16:
        return launch(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), reinterpret_cast<const llaisys::fp16_t *>(weight), bias, shape_A, shape_B, shape_C);
    case LLAISYS_DTYPE_BF16:
        return launch(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), reinterpret_cast<const llaisys::bf16_t *>(weight), bias, shape_A, shape_B, shape_C);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
