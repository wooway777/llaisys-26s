#include "rope_iluvatar.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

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
__global__ void ropeKernel(
    T *out,
    const T *input,
    const int64_t *pos_ids,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta) {

    const size_t pair_index =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    const size_t half_dim = head_dim / 2;

    const size_t total_pairs =
        seq_len * num_heads * half_dim;

    if (pair_index >= total_pairs) {
        return;
    }

    const size_t j = pair_index % half_dim;

    const size_t head_and_seq =
        pair_index / half_dim;

    const size_t head =
        head_and_seq % num_heads;

    const size_t seq =
        head_and_seq / num_heads;

    const size_t base =
        (seq * num_heads + head) * head_dim;

    const size_t first = base + j;
    const size_t second = base + half_dim + j;

    const float position =
        static_cast<float>(pos_ids[seq]);

    const float exponent =
        2.0f * static_cast<float>(j)
        / static_cast<float>(head_dim);

    const float angle =
        position / powf(theta, exponent);

    const float cosine = cosf(angle);
    const float sine = sinf(angle);

    const float a = toFloat(input[first]);
    const float b = toFloat(input[second]);

    out[first] = fromFloat<T>(
        a * cosine - b * sine);

    out[second] = fromFloat<T>(
        b * cosine + a * sine);
}

template <typename T>
void launchRope(
    std::byte *out,
    const std::byte *input,
    const std::byte *pos_ids,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta,
    llaisysStream_t stream) {

    const size_t total_pairs =
        seq_len * num_heads * (head_dim / 2);

    if (total_pairs == 0) {
        return;
    }

    constexpr unsigned int block_size = 256;

    const unsigned int grid_size =
        static_cast<unsigned int>(
            (total_pairs + block_size - 1)
            / block_size);

    ropeKernel<T>
        <<<grid_size,
           block_size,
           0,
           reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<T *>(out),
            reinterpret_cast<const T *>(input),
            reinterpret_cast<const int64_t *>(pos_ids),
            seq_len,
            num_heads,
            head_dim,
            theta);

    const cudaError_t status = cudaGetLastError();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

} // namespace

namespace llaisys::ops::iluvatar {

void rope(
    std::byte *out,
    const std::byte *input,
    const std::byte *pos_ids,
    llaisysDataType_t type,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta,
    llaisysStream_t stream) {

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchRope<float>(
            out,
            input,
            pos_ids,
            seq_len,
            num_heads,
            head_dim,
            theta,
            stream);

    case LLAISYS_DTYPE_F16:
        return launchRope<__half>(
            out,
            input,
            pos_ids,
            seq_len,
            num_heads,
            head_dim,
            theta,
            stream);

    case LLAISYS_DTYPE_BF16:
        return launchRope<__nv_bfloat16>(
            out,
            input,
            pos_ids,
            seq_len,
            num_heads,
            head_dim,
            theta,
            stream);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::iluvatar
