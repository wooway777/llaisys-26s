#include "swiglu_nvidia.cuh"
#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>

namespace llaisys::ops::nvidia {
namespace detail {
inline cudaStream_t cuda_stream(llaisysStream_t stream) {
    return static_cast<cudaStream_t>(stream);
}

inline void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline void check_launch(const char *operation) {
    check_cuda(cudaGetLastError(), operation);
}

template <typename T>
__device__ inline float to_float(T value) {
    return static_cast<float>(value);
}

template <>
__device__ inline float to_float<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ inline float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ inline T from_float(float value) {
    return static_cast<T>(value);
}

template <>
__device__ inline __half from_float<__half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ inline __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

inline unsigned int grid_size(size_t numel, unsigned int block_size) {
    return static_cast<unsigned int>((numel + block_size - 1) / block_size);
}
} // namespace detail

namespace {
template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float g = detail::to_float(gate[i]);
        out[i] = detail::from_float<T>(detail::to_float(up[i]) * g / (1.0f + expf(-g)));
    }
}
template <typename T>
void launch(std::byte *out, const std::byte *gate, const std::byte *up,
            size_t numel, cudaStream_t stream) {
    if (numel == 0) return;
    constexpr unsigned int block_size = 256;
    swiglu_kernel<<<detail::grid_size(numel, block_size), block_size, 0, stream>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(gate),
        reinterpret_cast<const T *>(up), numel);
    detail::check_launch("swiglu kernel launch failed");
}
}
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t type, size_t numel, llaisysStream_t stream) {
    const cudaStream_t s = detail::cuda_stream(stream);
    switch (type) {
    case LLAISYS_DTYPE_F32: return launch<float>(out, gate, up, numel, s);
    case LLAISYS_DTYPE_F16: return launch<__half>(out, gate, up, numel, s);
    case LLAISYS_DTYPE_BF16: return launch<__nv_bfloat16>(out, gate, up, numel, s);
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
