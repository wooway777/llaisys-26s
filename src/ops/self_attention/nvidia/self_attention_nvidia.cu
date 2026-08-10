#include "self_attention_nvidia.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>

#include <cmath>
#include <limits>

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
__global__ void attention_scores_kernel(float *scores, const T *q, const T *k,
                                        float scale, size_t seqlen, size_t nhead,
                                        size_t total_len, size_t nkvhead, size_t d) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = seqlen * nhead * total_len;
    if (index >= count) {
        return;
    }

    const size_t j = index % total_len;
    const size_t row = index / total_len;
    const size_t h = row % nhead;
    const size_t i = row / nhead;
    const size_t kv_h = h / (nhead / nkvhead);
    const size_t cur_pos = total_len - seqlen + i;
    if (j > cur_pos) {
        scores[index] = -CUDART_INF_F;
        return;
    }

    float dot = 0.0f;
    const size_t q_offset = (i * nhead + h) * d;
    const size_t k_offset = (j * nkvhead + kv_h) * d;
    for (size_t x = 0; x < d; ++x) {
        dot += detail::to_float(q[q_offset + x]) * detail::to_float(k[k_offset + x]);
    }
    scores[index] = dot * scale;
}

__global__ void softmax_kernel(float *scores, size_t rows, size_t total_len) {
    const size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    __shared__ float scratch[256];
    float local_max = -CUDART_INF_F;
    for (size_t j = threadIdx.x; j < total_len; j += blockDim.x) {
        local_max = fmaxf(local_max, scores[row * total_len + j]);
    }
    scratch[threadIdx.x] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    const float max_value = scratch[0];
    float local_sum = 0.0f;
    for (size_t j = threadIdx.x; j < total_len; j += blockDim.x) {
        const float value = expf(scores[row * total_len + j] - max_value);
        scores[row * total_len + j] = value;
        local_sum += value;
    }
    scratch[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }

    const float reciprocal_sum = 1.0f / scratch[0];
    for (size_t j = threadIdx.x; j < total_len; j += blockDim.x) {
        scores[row * total_len + j] *= reciprocal_sum;
    }
}

template <typename T>
__global__ void attention_value_kernel(T *attn_val, const float *scores, const T *v,
                                       size_t seqlen, size_t nhead, size_t dv,
                                       size_t total_len, size_t nkvhead) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t count = seqlen * nhead * dv;
    if (index >= count) {
        return;
    }

    const size_t x = index % dv;
    const size_t row = index / dv;
    const size_t h = row % nhead;
    const size_t kv_h = h / (nhead / nkvhead);
    float sum = 0.0f;
    for (size_t j = 0; j < total_len; ++j) {
        sum += scores[row * total_len + j] *
               detail::to_float(v[(j * nkvhead + kv_h) * dv + x]);
    }
    attn_val[index] = detail::from_float<T>(sum);
}

template <typename T>
void launch(std::byte *attn_val, const std::byte *q, const std::byte *k,
            const std::byte *v, float scale,
            size_t seqlen, size_t nhead, size_t dv,
            size_t total_len, size_t nkvhead, size_t d,
            cudaStream_t stream) {
    if (seqlen == 0 || nhead == 0 || dv == 0) {
        return;
    }

    const size_t rows = seqlen * nhead;
    const size_t score_count = rows * total_len;
    float *scores = nullptr;
    detail::check_cuda(cudaMalloc(&scores, score_count * sizeof(float)),
                       "self_attention cudaMalloc failed");
    try {
        constexpr unsigned int block_size = 256;
        attention_scores_kernel<<<detail::grid_size(score_count, block_size), block_size, 0, stream>>>(
            scores, reinterpret_cast<const T *>(q), reinterpret_cast<const T *>(k),
            scale, seqlen, nhead, total_len, nkvhead, d);
        detail::check_launch("self_attention score kernel launch failed");

        softmax_kernel<<<detail::grid_size(rows, 1), block_size, 0, stream>>>(
            scores, rows, total_len);
        detail::check_launch("self_attention softmax kernel launch failed");

        const size_t output_count = rows * dv;
        attention_value_kernel<<<detail::grid_size(output_count, block_size), block_size, 0, stream>>>(
            reinterpret_cast<T *>(attn_val), scores, reinterpret_cast<const T *>(v),
            seqlen, nhead, dv, total_len, nkvhead);
        detail::check_launch("self_attention value kernel launch failed");
    } catch (...) {
        cudaFree(scores);
        throw;
    }
    detail::check_cuda(cudaFree(scores), "self_attention cudaFree failed");
}

} // namespace

void self_attention(std::byte *attn_val, const std::byte *q,
                    const std::byte *k, const std::byte *v,
                    float scale, llaisysDataType_t type,
                    size_t seqlen, size_t nhead, size_t dv,
                    size_t total_len, size_t nkvhead, size_t d,
                    llaisysStream_t stream) {
    const cudaStream_t cuda_stream = detail::cuda_stream(stream);
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch<float>(attn_val, q, k, v, scale, seqlen, nhead, dv,
                             total_len, nkvhead, d, cuda_stream);
    case LLAISYS_DTYPE_F16:
        return launch<__half>(attn_val, q, k, v, scale, seqlen, nhead, dv,
                              total_len, nkvhead, d, cuda_stream);
    case LLAISYS_DTYPE_BF16:
        return launch<__nv_bfloat16>(attn_val, q, k, v, scale, seqlen, nhead, dv,
                                     total_len, nkvhead, d, cuda_stream);
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
