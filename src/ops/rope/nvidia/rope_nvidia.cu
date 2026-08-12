#include "rope_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// 核函数：每线程处理"前半"的一个维度 i，同时写出前后两半（与 CPU 版逻辑一致）。
// 后半的线程不做事，避免两个线程写同一个位置。
template <typename T>
__global__ void rope_kernel(const T *x, const int64_t *pos, T *out,
                            size_t seq_len, size_t n_heads, size_t head_dim, float theta) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t numel = seq_len * n_heads * head_dim;
    if (i >= numel) return;
    size_t half = head_dim / 2;
    size_t within = i % head_dim;               // head 内下标
    if (within >= half) return;                 // 后半由前半线程负责
    size_t base = i - within;                   // 当前 head 的起始下标
    size_t s = i / (n_heads * head_dim);        // 位置下标
    // 角度 = pos[s] / theta^(2*within/head_dim)，所有 head 共用同一套 sin/cos
    float angle = (float)pos[s] / powf(theta, 2.0f * (float)within / (float)head_dim);
    float c = cosf(angle), sn = sinf(angle);
    float a = (float)x[base + within];
    float b = (float)x[base + within + half];
    out[base + within] = (T)(a * c - b * sn);
    out[base + within + half] = (T)(b * c + a * sn);
}

template <typename T>
void rope_launch(std::byte *out, const std::byte *in, const std::byte *pos_ids, size_t seq_len, size_t n_heads, size_t head_dim, float theta, cudaStream_t stream) {
    int blocks, threads;
    config(seq_len * n_heads * head_dim, blocks, threads);
    rope_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const T *>(in),
                                                reinterpret_cast<const int64_t *>(pos_ids),
                                                reinterpret_cast<T *>(out),
                                                seq_len, n_heads, head_dim, theta);
}

} // namespace

void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, size_t seq_len, size_t n_heads, size_t head_dim, float theta, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, rope_launch, out, in, pos_ids, seq_len, n_heads, head_dim, theta, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia
