#include "rope_nvidia.cuh"
#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>
#include <cstdint>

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
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            float theta, size_t nhead, size_t d, size_t pair_count) {
    const size_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pair_count) return;
    const size_t half_d = d / 2;
    const size_t j = pair % half_d;
    const size_t token_head = pair / half_d;
    const size_t h = token_head % nhead;
    const size_t token = token_head / nhead;
    const size_t a_idx = token * nhead * d + h * d + j;
    const size_t b_idx = a_idx + half_d;
    const float frequency = static_cast<float>(pos_ids[token]) /
                            powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(d));
    float sin_value;
    float cos_value;
    sincosf(frequency, &sin_value, &cos_value);
    const float a = detail::to_float(in[a_idx]);
    const float b = detail::to_float(in[b_idx]);
    out[a_idx] = detail::from_float<T>(a * cos_value - b * sin_value);
    out[b_idx] = detail::from_float<T>(b * cos_value + a * sin_value);
}
template <typename T>
void launch(std::byte *out, const std::byte *in, const std::byte *pos_ids,
            float theta, size_t seqlen, size_t nhead, size_t d, cudaStream_t stream) {
    const size_t pairs = seqlen * nhead * (d / 2);
    if (pairs == 0) return;
    constexpr unsigned int block_size = 256;
    rope_kernel<<<detail::grid_size(pairs, block_size), block_size, 0, stream>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(in),
        reinterpret_cast<const int64_t *>(pos_ids), theta, nhead, d, pairs);
    detail::check_launch("rope kernel launch failed");
}
}
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          float theta, llaisysDataType_t type, size_t seqlen, size_t nhead,
          size_t d, llaisysStream_t stream) {
    const cudaStream_t s = detail::cuda_stream(stream);
    switch (type) {
    case LLAISYS_DTYPE_F32: return launch<float>(out, in, pos_ids, theta, seqlen, nhead, d, s);
    case LLAISYS_DTYPE_F16: return launch<__half>(out, in, pos_ids, theta, seqlen, nhead, d, s);
    case LLAISYS_DTYPE_BF16: return launch<__nv_bfloat16>(out, in, pos_ids, theta, seqlen, nhead, d, s);
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
