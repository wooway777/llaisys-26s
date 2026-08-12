#include "rope_nvidia.hpp"

#include "../../nvidia/common.cuh"

#include <cstdint>

namespace llaisys::ops::nvidia {

__global__ void ropeKernel(
    std::byte *out,
    const std::byte *in,
    const std::byte *pos_ids,
    llaisysDataType_t dtype,
    size_t seq_len,
    size_t n_head,
    size_t head_dim,
    float theta) {
    size_t half_dim = head_dim / 2;
    size_t total = seq_len * n_head * half_dim;
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }

    size_t d = i % half_dim;
    size_t tmp = i / half_dim;
    size_t h = tmp % n_head;
    size_t s = tmp / n_head;

    size_t base = (s * n_head + h) * head_dim;
    float a = loadScalar(in, base + d, dtype);
    float b = loadScalar(in, base + d + half_dim, dtype);

    int64_t pos = reinterpret_cast<const int64_t *>(pos_ids)[s];

    double exponent =
        2.0 * static_cast<double>(d) / static_cast<double>(head_dim);

    double denom =
        pow(static_cast<double>(theta), exponent);

    float phi =
        static_cast<float>(static_cast<double>(pos) / denom);

    float sin_v = sinf(phi);
    float cos_v = cosf(phi);

    storeScalar(out, base + d, dtype, a * cos_v - b * sin_v);
    storeScalar(out, base + d + half_dim, dtype, b * cos_v + a * sin_v);
}

void rope(
    std::byte *out,
    const std::byte *in,
    const std::byte *pos_ids,
    llaisysDataType_t dtype,
    size_t seq_len,
    size_t n_head,
    size_t head_dim,
    float theta,
    llaisysStream_t stream) {
    checkSupportedFloatDtype(dtype);

    size_t total = seq_len * n_head * (head_dim / 2);
    int threads = 256;
    ropeKernel<<<blocksFor(total, threads), threads, 0, toCudaStream(stream)>>>(
        out, in, pos_ids, dtype, seq_len, n_head, head_dim, theta);
    LLAISYS_CUDA_CHECK(cudaGetLastError());
}

} // namespace llaisys::ops::nvidia
