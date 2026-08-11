#include "../../nvidia/nvidia_kernel.cuh"
#include "../../nvidia/nvidia_ops.cuh"

#include <cmath>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void ropeKernel(T *out, const T *input, const int64_t *position_ids,
                           float theta, size_t heads, size_t head_dim,
                           size_t half_dim, size_t pair_count) {
    const size_t pair_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_index >= pair_count) {
        return;
    }
    const size_t pair = pair_index % half_dim;
    const size_t vector_index = pair_index / half_dim;
    const size_t token = vector_index / heads;
    const size_t base = vector_index * head_dim;
    const float exponent = 2.0f * static_cast<float>(pair)
                         / static_cast<float>(head_dim);
    const float angle = static_cast<float>(position_ids[token])
                      / powf(theta, exponent);
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float first = gpuLoad(input[base + pair]);
    const float second = gpuLoad(input[base + half_dim + pair]);
    gpuStoreValue(out, base + pair, first * cosine - second * sine);
    gpuStoreValue(out, base + half_dim + pair, second * cosine + first * sine);
}

template <typename T>
void launchRope(std::byte *out, const std::byte *input,
                const std::byte *position_ids, float theta, size_t seq_len,
                size_t heads, size_t head_dim, llaisysStream_t stream) {
    const size_t half_dim = head_dim / 2;
    const size_t pair_count = seq_len * heads * half_dim;
    ropeKernel<<<gpuCeilDiv(pair_count, GPU_BLOCK_SIZE), GPU_BLOCK_SIZE, 0,
                 llaisys::device::nvidia::gpu::stream(stream)>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(input),
        reinterpret_cast<const int64_t *>(position_ids), theta, heads,
        head_dim, half_dim, pair_count);
}

void rope(std::byte *out, const std::byte *input, const std::byte *position_ids,
          float theta, llaisysDataType_t dtype, size_t seq_len, size_t heads,
          size_t head_dim, llaisysStream_t stream) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        launchRope<float>(out, input, position_ids, theta, seq_len, heads, head_dim, stream);
        break;
    case LLAISYS_DTYPE_F16:
        launchRope<llaisys::fp16_t>(out, input, position_ids, theta, seq_len, heads, head_dim, stream);
        break;
    case LLAISYS_DTYPE_BF16:
        launchRope<llaisys::bf16_t>(out, input, position_ids, theta, seq_len, heads, head_dim, stream);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    LLAISYS_GPU_KERNEL_CHECK();
}

} // namespace llaisys::ops::nvidia
