#include "rope_nvidia.cuh"

#include "../../nvidia_common.cuh"

#include <cstdint>

// One thread per (seq, head, j) pair: rotate [a_j, b_j] by phi = pos / theta^(2j/d).
template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            size_t seqlen, size_t nhead, size_t dim, float theta) {
    const size_t half = dim / 2;
    const size_t total = seqlen * nhead * half;
    const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t j = idx % half;
    const size_t sh = idx / half;
    const size_t h = sh % nhead;
    const size_t s = sh / nhead;

    const float phi = static_cast<float>(pos_ids[s]) / powf(theta, 2.0f * static_cast<float>(j) / static_cast<float>(dim));
    const float c = cosf(phi);
    const float sn = sinf(phi);

    const size_t base = (s * nhead + h) * dim;
    const float a = llaisys::ops::nvidia::to_f32(in[base + j]);
    const float b = llaisys::ops::nvidia::to_f32(in[base + half + j]);
    out[base + j] = llaisys::ops::nvidia::from_f32<T>(a * c - b * sn);
    out[base + half + j] = llaisys::ops::nvidia::from_f32<T>(b * c + a * sn);
}

namespace llaisys::ops::nvidia {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t dtype, size_t seqlen, size_t nhead, size_t dim, float theta) {
    const size_t total = seqlen * nhead * (dim / 2);
    const int block = 256;
    const int grid = static_cast<int>((total + block - 1) / block);
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        rope_kernel<float><<<grid, block>>>(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                                            reinterpret_cast<const int64_t *>(pos_ids), seqlen, nhead, dim, theta);
        return;
    case LLAISYS_DTYPE_F16:
        rope_kernel<fp16_t><<<grid, block>>>(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
                                             reinterpret_cast<const int64_t *>(pos_ids), seqlen, nhead, dim, theta);
        return;
    case LLAISYS_DTYPE_BF16:
        rope_kernel<bf16_t><<<grid, block>>>(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
                                             reinterpret_cast<const int64_t *>(pos_ids), seqlen, nhead, dim, theta);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
