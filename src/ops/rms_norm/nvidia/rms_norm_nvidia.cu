#include "rms_norm_nvidia.hpp"

#include "../../../device/nvidia/nvidia_common.cuh"

#include <cmath>

#define RMS_NORM_BLOCK_SIZE 256

// One block per row: tree-reduce the sum of squares, then scale each element.
template <typename T>
__global__ void rmsNormKernel(T *out, const T *in, const T *weight, size_t hidden, float eps) {
    __shared__ float s_sumsq[RMS_NORM_BLOCK_SIZE];

    size_t row = blockIdx.x;
    const T *x = in + row * hidden;
    T *y = out + row * hidden;
    size_t tid = threadIdx.x;

    // Partial sum of squares over strided elements.
    float ss = 0.0f;
    for (size_t j = tid; j < hidden; j += RMS_NORM_BLOCK_SIZE) {
        float v = toFloat(x[j]);
        ss += v * v;
    }
    s_sumsq[tid] = ss;
    __syncthreads();

    // Tree reduction.
    for (size_t stride = RMS_NORM_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sumsq[tid] += s_sumsq[tid + stride];
        }
        __syncthreads();
    }

    float scale = 1.0f / sqrtf(s_sumsq[0] / static_cast<float>(hidden) + eps);
    for (size_t j = tid; j < hidden; j += RMS_NORM_BLOCK_SIZE) {
        y[j] = fromFloat<T>(toFloat(x[j]) * scale * toFloat(weight[j]));
    }
}

namespace llaisys::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t rows,
              size_t hidden, float eps) {
    dim3 blockDim(RMS_NORM_BLOCK_SIZE);
    dim3 gridDim(rows);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        rmsNormKernel<float><<<gridDim, blockDim>>>(reinterpret_cast<float *>(out),
                                                    reinterpret_cast<const float *>(in),
                                                    reinterpret_cast<const float *>(weight), hidden, eps);
        break;
    case LLAISYS_DTYPE_BF16:
        rmsNormKernel<__nv_bfloat16><<<gridDim, blockDim>>>(reinterpret_cast<__nv_bfloat16 *>(out),
                                                            reinterpret_cast<const __nv_bfloat16 *>(in),
                                                            reinterpret_cast<const __nv_bfloat16 *>(weight), hidden,
                                                            eps);
        break;
    case LLAISYS_DTYPE_F16:
        rmsNormKernel<__half><<<gridDim, blockDim>>>(reinterpret_cast<__half *>(out),
                                                     reinterpret_cast<const __half *>(in),
                                                     reinterpret_cast<const __half *>(weight), hidden, eps);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
}
} // namespace llaisys::ops::nvidia
