#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"

#include <cmath>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void attentionScoresKernel(float *scores, const T *query,
                                      const T *key, float scale, size_t seq_len,
                                      size_t heads, size_t kv_heads,
                                      size_t key_dim, size_t total_len) {
    const size_t row = blockIdx.x;
    const size_t query_index = row / heads;
    const size_t head = row % heads;
    const size_t kv_head = head / (heads / kv_heads);
    const size_t max_key = total_len - seq_len + query_index;
    const T *query_vector = query + (query_index * heads + head) * key_dim;

    for (size_t key_index = threadIdx.x; key_index < total_len; key_index += blockDim.x) {
        float score = GPU_LOWEST_FLOAT;
        if (key_index <= max_key) {
            const T *key_vector = key + (key_index * kv_heads + kv_head) * key_dim;
            score = 0.0f;
            for (size_t dim = 0; dim < key_dim; ++dim) {
                score += gpuLoad(query_vector[dim]) * gpuLoad(key_vector[dim]);
            }
            score *= scale;
        }
        scores[row * total_len + key_index] = score;
    }
}

__global__ void attentionSoftmaxKernel(float *scores, size_t total_len) {
    __shared__ float reduction[GPU_BLOCK_SIZE];
    float local_max = GPU_LOWEST_FLOAT;
    const size_t row_offset = static_cast<size_t>(blockIdx.x) * total_len;
    for (size_t index = threadIdx.x; index < total_len; index += blockDim.x) {
        local_max = fmaxf(local_max, scores[row_offset + index]);
    }
    reduction[threadIdx.x] = local_max;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x],
                                           reduction[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float row_max = reduction[0];

    float local_sum = 0.0f;
    for (size_t index = threadIdx.x; index < total_len; index += blockDim.x) {
        local_sum += expf(scores[row_offset + index] - row_max);
    }
    reduction[threadIdx.x] = local_sum;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inverse_sum = 1.0f / reduction[0];
    for (size_t index = threadIdx.x; index < total_len; index += blockDim.x) {
        scores[row_offset + index] =
            expf(scores[row_offset + index] - row_max) * inverse_sum;
    }
}

template <typename T>
__global__ void attentionOutputKernel(T *out, const float *scores,
                                      const T *value, size_t output_numel,
                                      size_t heads, size_t kv_heads,
                                      size_t value_dim, size_t total_len) {
    const size_t output_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (output_index >= output_numel) {
        return;
    }
    const size_t dim = output_index % value_dim;
    const size_t row = output_index / value_dim;
    const size_t head = row % heads;
    const size_t kv_head = head / (heads / kv_heads);
    float result = 0.0f;
    for (size_t key_index = 0; key_index < total_len; ++key_index) {
        const size_t value_index = (key_index * kv_heads + kv_head) * value_dim + dim;
        result += scores[row * total_len + key_index] * gpuLoad(value[value_index]);
    }
    gpuStoreValue(out, output_index, result);
}

template <typename T>
void launchSelfAttention(std::byte *out, const std::byte *query,
                         const std::byte *key, const std::byte *value,
                         float *scores, float scale, size_t seq_len,
                         size_t heads, size_t kv_heads, size_t key_dim,
                         size_t value_dim, size_t total_len,
                         llaisysStream_t stream) {
    const size_t rows = seq_len * heads;
    auto gpu_stream = llaisys::device::nvidia::gpu::stream(stream);
    attentionScoresKernel<<<rows, GPU_BLOCK_SIZE, 0, gpu_stream>>>(
        scores, reinterpret_cast<const T *>(query),
        reinterpret_cast<const T *>(key), scale, seq_len, heads, kv_heads,
        key_dim, total_len);
    attentionSoftmaxKernel<<<rows, GPU_BLOCK_SIZE, 0, gpu_stream>>>(scores, total_len);
    const size_t output_numel = rows * value_dim;
    attentionOutputKernel<<<gpuCeilDiv(output_numel, GPU_BLOCK_SIZE),
                            GPU_BLOCK_SIZE, 0, gpu_stream>>>(
        reinterpret_cast<T *>(out), scores, reinterpret_cast<const T *>(value),
        output_numel, heads, kv_heads, value_dim, total_len);
}

void selfAttention(std::byte *out, const std::byte *query, const std::byte *key,
                   const std::byte *value, llaisysDataType_t dtype, float scale,
                   size_t seq_len, size_t heads, size_t kv_heads, size_t key_dim,
                   size_t value_dim, size_t total_len, llaisysStream_t stream) {
    const size_t score_count = seq_len * heads * total_len;
    float *scores = nullptr;
    LLAISYS_GPU_CHECK(llaisys::device::nvidia::gpu::mallocDevice(
        reinterpret_cast<void **>(&scores), score_count * sizeof(float)));
    try {
        switch (dtype) {
        case LLAISYS_DTYPE_F32:
            launchSelfAttention<float>(out, query, key, value, scores, scale,
                                       seq_len, heads, kv_heads, key_dim,
                                       value_dim, total_len, stream);
            break;
        case LLAISYS_DTYPE_F16:
            launchSelfAttention<llaisys::fp16_t>(out, query, key, value, scores,
                                                  scale, seq_len, heads, kv_heads,
                                                  key_dim, value_dim, total_len, stream);
            break;
        case LLAISYS_DTYPE_BF16:
            launchSelfAttention<llaisys::bf16_t>(out, query, key, value, scores,
                                                  scale, seq_len, heads, kv_heads,
                                                  key_dim, value_dim, total_len, stream);
            break;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
        }
        LLAISYS_GPU_KERNEL_CHECK();
    } catch (...) {
        llaisys::device::nvidia::gpu::freeDevice(scores);
        throw;
    }
    LLAISYS_GPU_CHECK(llaisys::device::nvidia::gpu::freeDevice(scores));
}

} // namespace llaisys::ops::nvidia
