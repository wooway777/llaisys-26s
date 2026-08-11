#include "rope_nvidia.cuh"
#include "../../nvidia_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void ropeKernel(T *out, const T *in, const int64_t *pos_ids, size_t seq_len, size_t num_heads, size_t head_dim, float theta) {
    size_t half = head_dim / 2;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seq_len * num_heads * half;
    if (idx < total) {
        size_t j = idx % half;
        size_t head = (idx / half) % num_heads;
        size_t token = idx / (half * num_heads);
        size_t base = token * num_heads * head_dim + head * head_dim + j;

        float angle = static_cast<float>(pos_ids[token]) / powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
        float c = cosf(angle);
        float s = sinf(angle);
        float a = llaisys::ops::nvidia::toFloat(in[base]);
        float b = llaisys::ops::nvidia::toFloat(in[base + half]);
        out[base] = llaisys::ops::nvidia::fromFloat<T>(a * c - b * s);
        out[base + half] = llaisys::ops::nvidia::fromFloat<T>(b * c + a * s);
    }
}

template <typename T>
void launch(T *out, const T *in, const std::byte *pos_ids, size_t seq_len, size_t num_heads, size_t head_dim, float theta) {
    int block = 256;
    size_t total = seq_len * num_heads * (head_dim / 2);
    ropeKernel<<<llaisys::ops::nvidia::gridSize(total, block), block>>>(out, in, reinterpret_cast<const int64_t *>(pos_ids), seq_len, num_heads, head_dim, theta);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}
} // namespace

namespace llaisys::ops::nvidia {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t num_heads, size_t head_dim, float theta) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launch(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), pos_ids, seq_len, num_heads, head_dim, theta);
    case LLAISYS_DTYPE_F16:
        return launch(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), pos_ids, seq_len, num_heads, head_dim, theta);
    case LLAISYS_DTYPE_BF16:
        return launch(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), pos_ids, seq_len, num_heads, head_dim, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
