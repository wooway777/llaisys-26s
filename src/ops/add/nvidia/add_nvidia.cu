#include "add_nvidia.hpp"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <iostream>
#include <stdexcept>

// Convert CUDA native half-precision types to/from float.
// Computations are done in float32 for numerical stability.
template <typename T>
__device__ inline float toFloat(T val);
template <typename T>
__device__ inline T fromFloat(float val);

template <>
__device__ inline float toFloat<float>(float val) {
    return val;
}
template <>
__device__ inline float fromFloat<float>(float val) {
    return val;
}

template <>
__device__ inline float toFloat<__half>(__half val) {
    return __half2float(val);
}
template <>
__device__ inline __half fromFloat<__half>(float val) {
    return __float2half(val);
}

template <>
__device__ inline float toFloat<__nv_bfloat16>(__nv_bfloat16 val) {
    return __bfloat162float(val);
}
template <>
__device__ inline __nv_bfloat16 fromFloat<__nv_bfloat16>(float val) {
    return __float2bfloat16(val);
}

template <typename T>
__global__ void addKernel(T *c, const T *a, const T *b, size_t numel) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) {
        c[idx] = fromFloat<T>(toFloat(a[idx]) + toFloat(b[idx]));
    }
}

static void checkCudaError(cudaError_t err) {
    if (err != cudaSuccess) {
        std::cerr << "[ERROR] CUDA error: " << cudaGetErrorString(err) << EXCEPTION_LOCATION_MSG << std::endl;
        throw std::runtime_error("CUDA error");
    }
}

namespace llaisys::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    dim3 blockDim(256);
    dim3 gridDim((numel + blockDim.x - 1) / blockDim.x);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        addKernel<float><<<gridDim, blockDim>>>(reinterpret_cast<float *>(c), reinterpret_cast<const float *>(a),
                                                reinterpret_cast<const float *>(b), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        addKernel<__nv_bfloat16><<<gridDim, blockDim>>>(reinterpret_cast<__nv_bfloat16 *>(c),
                                                        reinterpret_cast<const __nv_bfloat16 *>(a),
                                                        reinterpret_cast<const __nv_bfloat16 *>(b), numel);
        break;
    case LLAISYS_DTYPE_F16:
        addKernel<__half><<<gridDim, blockDim>>>(reinterpret_cast<__half *>(c), reinterpret_cast<const __half *>(a),
                                                 reinterpret_cast<const __half *>(b), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
}
} // namespace llaisys::ops::nvidia
