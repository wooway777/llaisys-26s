#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"

#include <cmath>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void rmsNormKernel(T *out, const T *input, const T *weight,
                              float eps, size_t cols) {
    __shared__ float sums[GPU_BLOCK_SIZE];
    const size_t row = blockIdx.x;
    float local_sum = 0.0f;
    for (size_t col = threadIdx.x; col < cols; col += blockDim.x) {
        const float value = gpuLoad(input[row * cols + col]);
        local_sum += value * value;
    }
    sums[threadIdx.x] = local_sum;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        }
        __syncthreads();
    }

    const float scale = 1.0f / sqrtf(sums[0] / static_cast<float>(cols) + eps);
    for (size_t col = threadIdx.x; col < cols; col += blockDim.x) {
        const size_t index = row * cols + col;
        gpuStoreValue(out, index, gpuLoad(input[index]) * gpuLoad(weight[col]) * scale);
    }
}

template <typename T>
void launchRmsNorm(std::byte *out, const std::byte *input,
                   const std::byte *weight, float eps, size_t rows,
                   size_t cols, llaisysStream_t stream) {
    rmsNormKernel<<<rows, GPU_BLOCK_SIZE, 0,
                    llaisys::device::nvidia::gpu::stream(stream)>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(input),
        reinterpret_cast<const T *>(weight), eps, cols);
}

void rmsNorm(std::byte *out, const std::byte *input, const std::byte *weight,
             float eps, llaisysDataType_t dtype, size_t rows, size_t cols,
             llaisysStream_t stream) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        launchRmsNorm<float>(out, input, weight, eps, rows, cols, stream);
        break;
    case LLAISYS_DTYPE_F16:
        launchRmsNorm<llaisys::fp16_t>(out, input, weight, eps, rows, cols, stream);
        break;
    case LLAISYS_DTYPE_BF16:
        launchRmsNorm<llaisys::bf16_t>(out, input, weight, eps, rows, cols, stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    LLAISYS_GPU_KERNEL_CHECK();
}

} // namespace llaisys::ops::nvidia
