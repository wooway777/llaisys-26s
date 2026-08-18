#include "rms_norm_iluvatar.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr unsigned int BLOCK_SIZE = 256;

template <typename T>
__device__ float toFloat(T value) {
    return static_cast<float>(value);
}

template <>
__device__ float toFloat(__half value) {
    return __half2float(value);
}

template <>
__device__ float toFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ T fromFloat(float value) {
    return static_cast<T>(value);
}

template <>
__device__ __half fromFloat(float value) {
    return __float2half(value);
}

template <>
__device__ __nv_bfloat16 fromFloat(float value) {
    return __float2bfloat16(value);
}

template <typename T>
__global__ void rmsNormKernel(
    T *out,
    const T *input,
    const T *weight,
    size_t rows,
    size_t features,
    float eps) {

    const size_t row =
        static_cast<size_t>(blockIdx.x);

    if (row >= rows) {
        return;
    }

    __shared__ float square_sums[BLOCK_SIZE];

    float local_sum = 0.0f;

    // 每个线程处理当前行中的一部分特征。
    for (size_t col = threadIdx.x;
         col < features;
         col += blockDim.x) {

        const float value =
            toFloat(input[row * features + col]);

        local_sum += value * value;
    }

    square_sums[threadIdx.x] = local_sum;

    __syncthreads();

    // 归约得到当前行的平方和。
    for (unsigned int offset = BLOCK_SIZE / 2;
         offset > 0;
         offset /= 2) {

        if (threadIdx.x < offset) {
            square_sums[threadIdx.x] +=
                square_sums[threadIdx.x + offset];
        }

        __syncthreads();
    }

    const float mean_square =
        square_sums[0] / static_cast<float>(features);

    const float inverse_rms =
        rsqrtf(mean_square + eps);

    // 使用当前行的 inverse RMS 归一化并乘以权重。
    for (size_t col = threadIdx.x;
         col < features;
         col += blockDim.x) {

        const size_t index = row * features + col;

        const float input_value =
            toFloat(input[index]);

        const float weight_value =
            toFloat(weight[col]);

        out[index] = fromFloat<T>(
            input_value * inverse_rms * weight_value);
    }
}

template <typename T>
void launchRmsNorm(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    size_t rows,
    size_t features,
    float eps,
    llaisysStream_t stream) {

    if (rows == 0) {
        return;
    }

    rmsNormKernel<T>
        <<<static_cast<unsigned int>(rows),
           BLOCK_SIZE,
           0,
           reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<T *>(out),
            reinterpret_cast<const T *>(input),
            reinterpret_cast<const T *>(weight),
            rows,
            features,
            eps);

    const cudaError_t status = cudaGetLastError();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

} // namespace

namespace llaisys::ops::iluvatar {

void rms_norm(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    llaisysDataType_t type,
    size_t rows,
    size_t features,
    float eps,
    llaisysStream_t stream) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchRmsNorm<float>(
            out,
            input,
            weight,
            rows,
            features,
            eps,
            stream);

    case LLAISYS_DTYPE_F16:
        return launchRmsNorm<__half>(
            out,
            input,
            weight,
            rows,
            features,
            eps,
            stream);

    case LLAISYS_DTYPE_BF16:
        return launchRmsNorm<__nv_bfloat16>(
            out,
            input,
            weight,
            rows,
            features,
            eps,
            stream);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::iluvatar
