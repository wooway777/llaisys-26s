#include "argmax_nvidia.cuh"
#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>
#include <cstdint>
#include <stdexcept>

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
template <typename T, unsigned int BLOCK_SIZE>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    __shared__ float values[BLOCK_SIZE];
    __shared__ int64_t indices[BLOCK_SIZE];
    float local_value = -CUDART_INF_F;
    int64_t local_index = INT64_MAX;
    for (size_t i = threadIdx.x; i < numel; i += BLOCK_SIZE) {
        const float value = detail::to_float(vals[i]);
        if (value > local_value || (value == local_value && static_cast<int64_t>(i) < local_index)) {
            local_value = value;
            local_index = static_cast<int64_t>(i);
        }
    }
    values[threadIdx.x] = local_value;
    indices[threadIdx.x] = local_index;
    __syncthreads();
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            const float other_value = values[threadIdx.x + stride];
            const int64_t other_index = indices[threadIdx.x + stride];
            if (other_value > values[threadIdx.x] ||
                (other_value == values[threadIdx.x] && other_index < indices[threadIdx.x])) {
                values[threadIdx.x] = other_value;
                indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *max_idx = indices[0];
        *max_val = vals[indices[0]];
    }
}
template <typename T>
void launch(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            size_t numel, cudaStream_t stream) {
    constexpr unsigned int block_size = 256;
    argmax_kernel<T, block_size><<<1, block_size, 0, stream>>>(
        reinterpret_cast<int64_t *>(max_idx), reinterpret_cast<T *>(max_val),
        reinterpret_cast<const T *>(vals), numel);
    detail::check_launch("argmax kernel launch failed");
}
}
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t type, size_t numel, llaisysStream_t stream) {
    if (numel == 0) throw std::invalid_argument("Argmax requires a non-empty input");
    const cudaStream_t s = detail::cuda_stream(stream);
    switch (type) {
    case LLAISYS_DTYPE_F32: return launch<float>(max_idx, max_val, vals, numel, s);
    case LLAISYS_DTYPE_F16: return launch<__half>(max_idx, max_val, vals, numel, s);
    case LLAISYS_DTYPE_BF16: return launch<__nv_bfloat16>(max_idx, max_val, vals, numel, s);
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
