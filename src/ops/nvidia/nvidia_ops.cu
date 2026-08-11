#include "nvidia_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace llaisys::ops::nvidia {
namespace {

constexpr int THREADS = 256;
constexpr int TILE = 16;

void checkCuda(cudaError_t status, const char *expression, const char *file, int line) {
    if (status == cudaSuccess) {
        return;
    }
    std::ostringstream message;
    message << "CUDA operator error at " << file << ':' << line << " after "
            << expression << ": " << cudaGetErrorString(status);
    throw std::runtime_error(message.str());
}

#define CUDA_CHECK(expression) checkCuda((expression), #expression, __FILE__, __LINE__)
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

template <typename T>
__device__ float toFloat(T value) {
    return static_cast<float>(value);
}

template <>
__device__ float toFloat<half>(half value) {
    return __half2float(value);
}

template <>
__device__ float toFloat<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ T fromFloat(float value) {
    return static_cast<T>(value);
}

template <>
__device__ half fromFloat<half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ __nv_bfloat16 fromFloat<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

template <typename T>
__global__ void addKernel(T *out, const T *a, const T *b, size_t numel) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < numel) {
        out[index] = fromFloat<T>(toFloat(a[index]) + toFloat(b[index]));
    }
}

template <typename T>
__global__ void argmaxKernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    size_t best_index = 0;
    float best_value = toFloat(vals[0]);
    for (size_t index = 1; index < numel; ++index) {
        const float value = toFloat(vals[index]);
        if (value > best_value) {
            best_value = value;
            best_index = index;
        }
    }
    max_idx[0] = static_cast<int64_t>(best_index);
    max_val[0] = vals[best_index];
}

template <typename T>
__global__ void embeddingKernel(
    T *out,
    const int64_t *index,
    const T *weight,
    size_t index_count,
    size_t hidden_size) {
    const size_t linear = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t numel = index_count * hidden_size;
    if (linear < numel) {
        const size_t row = linear / hidden_size;
        const size_t col = linear % hidden_size;
        out[linear] = weight[static_cast<size_t>(index[row]) * hidden_size + col];
    }
}

__global__ void copyBytesKernel(unsigned char *out, const unsigned char *in, size_t bytes) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < bytes) {
        out[index] = in[index];
    }
}

template <typename T>
__global__ void linearKernel(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t rows,
    size_t in_features,
    size_t out_features) {
    __shared__ float input_tile[TILE][TILE];
    __shared__ float weight_tile[TILE][TILE];

    const size_t row = static_cast<size_t>(blockIdx.y) * TILE + threadIdx.y;
    const size_t col = static_cast<size_t>(blockIdx.x) * TILE + threadIdx.x;
    float accumulator = 0.0f;

    for (size_t tile_start = 0; tile_start < in_features; tile_start += TILE) {
        const size_t input_col = tile_start + threadIdx.x;
        const size_t weight_col = tile_start + threadIdx.y;
        input_tile[threadIdx.y][threadIdx.x] =
            row < rows && input_col < in_features
                ? toFloat(in[row * in_features + input_col])
                : 0.0f;
        weight_tile[threadIdx.y][threadIdx.x] =
            col < out_features && weight_col < in_features
                ? toFloat(weight[col * in_features + weight_col])
                : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k_index = 0; k_index < TILE; ++k_index) {
            accumulator += input_tile[threadIdx.y][k_index]
                         * weight_tile[k_index][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < rows && col < out_features) {
        if (bias != nullptr) {
            accumulator += toFloat(bias[col]);
        }
        out[row * out_features + col] = fromFloat<T>(accumulator);
    }
}

template <typename T>
__global__ void rmsNormKernel(
    T *out,
    const T *in,
    const T *weight,
    size_t hidden_size,
    float eps) {
    __shared__ float reduction[THREADS];
    __shared__ float inverse_rms;
    const size_t row = blockIdx.x;
    float local_sum = 0.0f;
    for (size_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
        const float value = toFloat(in[row * hidden_size + col]);
        local_sum += value * value;
    }
    reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        inverse_rms = rsqrtf(reduction[0] / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    for (size_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
        const size_t index = row * hidden_size + col;
        out[index] = fromFloat<T>(toFloat(in[index]) * inverse_rms * toFloat(weight[col]));
    }
}

template <typename T>
__global__ void ropeKernel(
    T *out,
    const T *in,
    const int64_t *positions,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta) {
    const size_t half_dim = head_dim / 2;
    const size_t pair_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t pair_count = seq_len * num_heads * half_dim;
    if (pair_index >= pair_count) {
        return;
    }
    const size_t dim = pair_index % half_dim;
    const size_t head_token = pair_index / half_dim;
    const size_t token = head_token / num_heads;
    const size_t base = head_token * head_dim;
    const float exponent = 2.0f * static_cast<float>(dim) / static_cast<float>(head_dim);
    const float angle = static_cast<float>(positions[token]) / powf(theta, exponent);
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float first = toFloat(in[base + dim]);
    const float second = toFloat(in[base + half_dim + dim]);
    out[base + dim] = fromFloat<T>(first * cosine - second * sine);
    out[base + half_dim + dim] = fromFloat<T>(second * cosine + first * sine);
}

template <typename T>
__global__ void swigluKernel(T *out, const T *gate, const T *up, size_t numel) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < numel) {
        const float gate_value = toFloat(gate[index]);
        const float activated = gate_value / (1.0f + expf(-gate_value));
        out[index] = fromFloat<T>(activated * toFloat(up[index]));
    }
}

template <typename T>
__global__ void selfAttentionKernel(
    T *out,
    const T *q,
    const T *k,
    const T *v,
    size_t query_len,
    size_t total_len,
    size_t num_query_heads,
    size_t num_kv_heads,
    size_t qk_dim,
    size_t value_dim,
    float scale) {
    extern __shared__ float scores[];
    __shared__ float reduction[THREADS];
    const size_t query_index = blockIdx.x;
    const size_t query_head = blockIdx.y;
    const size_t group_size = num_query_heads / num_kv_heads;
    const size_t kv_head = query_head / group_size;
    const size_t allowed_len = total_len - query_len + query_index + 1;
    const size_t query_offset = (query_index * num_query_heads + query_head) * qk_dim;

    float local_max = -INFINITY;
    for (size_t key_index = threadIdx.x; key_index < allowed_len; key_index += blockDim.x) {
        const size_t key_offset = (key_index * num_kv_heads + kv_head) * qk_dim;
        float score = 0.0f;
        for (size_t dim = 0; dim < qk_dim; ++dim) {
            score += toFloat(q[query_offset + dim]) * toFloat(k[key_offset + dim]);
        }
        score *= scale;
        scores[key_index] = score;
        local_max = fmaxf(local_max, score);
    }
    reduction[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float max_score = reduction[0];

    float local_sum = 0.0f;
    for (size_t key_index = threadIdx.x; key_index < allowed_len; key_index += blockDim.x) {
        const float probability = expf(scores[key_index] - max_score);
        scores[key_index] = probability;
        local_sum += probability;
    }
    reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inverse_sum = 1.0f / reduction[0];
    __syncthreads();

    const size_t output_offset = (query_index * num_query_heads + query_head) * value_dim;
    for (size_t value_index = threadIdx.x; value_index < value_dim; value_index += blockDim.x) {
        float result = 0.0f;
        for (size_t key_index = 0; key_index < allowed_len; ++key_index) {
            const size_t value_offset =
                (key_index * num_kv_heads + kv_head) * value_dim + value_index;
            result += scores[key_index] * inverse_sum * toFloat(v[value_offset]);
        }
        out[output_offset + value_index] = fromFloat<T>(result);
    }
}

template <typename T>
void launchAdd(std::byte *out, const std::byte *a, const std::byte *b, size_t numel) {
    const int blocks = static_cast<int>((numel + THREADS - 1) / THREADS);
    addKernel<T><<<blocks, THREADS>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(a),
        reinterpret_cast<const T *>(b), numel);
    CUDA_CHECK_LAUNCH();
}

template <typename T>
void launchArgmax(std::byte *idx, std::byte *val, const std::byte *vals, size_t numel) {
    argmaxKernel<T><<<1, 1>>>(
        reinterpret_cast<int64_t *>(idx), reinterpret_cast<T *>(val),
        reinterpret_cast<const T *>(vals), numel);
    CUDA_CHECK_LAUNCH();
}

template <typename T>
void launchEmbedding(
    std::byte *out, const std::byte *index, const std::byte *weight,
    size_t count, size_t hidden) {
    const size_t numel = count * hidden;
    const int blocks = static_cast<int>((numel + THREADS - 1) / THREADS);
    embeddingKernel<T><<<blocks, THREADS>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const int64_t *>(index),
        reinterpret_cast<const T *>(weight), count, hidden);
    CUDA_CHECK_LAUNCH();
}

template <typename T>
void launchLinear(
    std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
    size_t rows, size_t in_features, size_t out_features) {
    const dim3 block(TILE, TILE);
    const dim3 grid((out_features + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    linearKernel<T><<<grid, block>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(in),
        reinterpret_cast<const T *>(weight),
        bias == nullptr ? nullptr : reinterpret_cast<const T *>(bias),
        rows, in_features, out_features);
    CUDA_CHECK_LAUNCH();
}

template <typename T>
void launchRmsNorm(
    std::byte *out, const std::byte *in, const std::byte *weight,
    size_t rows, size_t hidden_size, float eps) {
    rmsNormKernel<T><<<static_cast<int>(rows), THREADS>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(in),
        reinterpret_cast<const T *>(weight), hidden_size, eps);
    CUDA_CHECK_LAUNCH();
}

template <typename T>
void launchRope(
    std::byte *out, const std::byte *in, const std::byte *positions,
    size_t seq_len, size_t num_heads, size_t head_dim, float theta) {
    const size_t count = seq_len * num_heads * (head_dim / 2);
    const int blocks = static_cast<int>((count + THREADS - 1) / THREADS);
    ropeKernel<T><<<blocks, THREADS>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(in),
        reinterpret_cast<const int64_t *>(positions),
        seq_len, num_heads, head_dim, theta);
    CUDA_CHECK_LAUNCH();
}

template <typename T>
void launchSwiglu(std::byte *out, const std::byte *gate, const std::byte *up, size_t numel) {
    const int blocks = static_cast<int>((numel + THREADS - 1) / THREADS);
    swigluKernel<T><<<blocks, THREADS>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(gate),
        reinterpret_cast<const T *>(up), numel);
    CUDA_CHECK_LAUNCH();
}

template <typename T>
void launchAttention(
    std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v,
    size_t query_len, size_t total_len, size_t num_query_heads, size_t num_kv_heads,
    size_t qk_dim, size_t value_dim, float scale) {
    const dim3 grid(query_len, num_query_heads);
    const size_t shared_bytes = total_len * sizeof(float);
    selfAttentionKernel<T><<<grid, THREADS, shared_bytes>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(q),
        reinterpret_cast<const T *>(k), reinterpret_cast<const T *>(v),
        query_len, total_len, num_query_heads, num_kv_heads,
        qk_dim, value_dim, scale);
    CUDA_CHECK_LAUNCH();
}

#define DISPATCH_FLOAT_TYPES(dtype, call)                                      \
    switch (dtype) {                                                           \
    case LLAISYS_DTYPE_F32:                                                    \
        return call(float);                                                    \
    case LLAISYS_DTYPE_F16:                                                    \
        return call(half);                                                     \
    case LLAISYS_DTYPE_BF16:                                                   \
        return call(__nv_bfloat16);                                            \
    default:                                                                   \
        throw std::invalid_argument(                                           \
            "NVIDIA operator supports only F32, F16 and BF16");               \
    }

} // namespace

void add(
    std::byte *out, const std::byte *a, const std::byte *b,
    llaisysDataType_t dtype, size_t numel) {
#define CALL(T) launchAdd<T>(out, a, b, numel)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

void argmax(
    std::byte *idx, std::byte *val, const std::byte *vals,
    llaisysDataType_t dtype, size_t numel) {
#define CALL(T) launchArgmax<T>(idx, val, vals, numel)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

void embedding(
    std::byte *out, const std::byte *index, const std::byte *weight,
    llaisysDataType_t dtype, size_t count, size_t hidden) {
#define CALL(T) launchEmbedding<T>(out, index, weight, count, hidden)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

void rearrange(std::byte *out, const std::byte *in, size_t bytes) {
    const int blocks = static_cast<int>((bytes + THREADS - 1) / THREADS);
    copyBytesKernel<<<blocks, THREADS>>>(
        reinterpret_cast<unsigned char *>(out),
        reinterpret_cast<const unsigned char *>(in), bytes);
    CUDA_CHECK_LAUNCH();
}

void linear(
    std::byte *out, const std::byte *in, const std::byte *weight,
    const std::byte *bias, llaisysDataType_t dtype,
    size_t rows, size_t in_features, size_t out_features) {
#define CALL(T) launchLinear<T>(out, in, weight, bias, rows, in_features, out_features)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

void rms_norm(
    std::byte *out, const std::byte *in, const std::byte *weight,
    llaisysDataType_t dtype, size_t rows, size_t hidden_size, float eps) {
#define CALL(T) launchRmsNorm<T>(out, in, weight, rows, hidden_size, eps)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

void rope(
    std::byte *out, const std::byte *in, const std::byte *positions,
    llaisysDataType_t dtype, size_t seq_len, size_t num_heads,
    size_t head_dim, float theta) {
#define CALL(T) launchRope<T>(out, in, positions, seq_len, num_heads, head_dim, theta)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

void swiglu(
    std::byte *out, const std::byte *gate, const std::byte *up,
    llaisysDataType_t dtype, size_t numel) {
#define CALL(T) launchSwiglu<T>(out, gate, up, numel)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

void self_attention(
    std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v,
    llaisysDataType_t dtype, size_t query_len, size_t total_len,
    size_t num_query_heads, size_t num_kv_heads, size_t qk_dim,
    size_t value_dim, float scale) {
#define CALL(T) launchAttention<T>(out, q, k, v, query_len, total_len, num_query_heads, num_kv_heads, qk_dim, value_dim, scale)
    DISPATCH_FLOAT_TYPES(dtype, CALL)
#undef CALL
}

} // namespace llaisys::ops::nvidia
