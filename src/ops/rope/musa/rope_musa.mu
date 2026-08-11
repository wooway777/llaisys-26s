#include "rope_musa.hpp"

#include "../../../utils.hpp"

#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <cmath>
#include <cstdint>

namespace llaisys::ops::musa {

template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            float theta, size_t seqlen, size_t nhead, size_t d) {
    size_t half_d = d / 2;
    size_t total_elems = seqlen * nhead * d;

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;

    size_t i = idx / (nhead * d);
    size_t rem = idx % (nhead * d);
    size_t h = rem / d;
    size_t j = rem % d;

    if (j < half_d) {
        int64_t p = pos_ids[i];

        float phi = static_cast<float>(p) / std::pow(theta, 2.0f * j / static_cast<float>(d));
        float cos_phi = cosf(phi);
        float sin_phi = sinf(phi);

        size_t base = i * nhead * d + h * d;
        float a = static_cast<float>(in[base + j]);
        float b = static_cast<float>(in[base + half_d + j]);

        float a_out = a * cos_phi - b * sin_phi;
        float b_out = b * cos_phi + a * sin_phi;

        out[base + j] = static_cast<T>(a_out);
        out[base + half_d + j] = static_cast<T>(b_out);
    }
}

void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids, float theta, llaisysDataType_t type, size_t seqlen, size_t nhead, size_t d) {
    if (seqlen == 0 || nhead == 0 || d == 0) return;
    if (d % 2 != 0) {
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }

    size_t total = seqlen * nhead * d;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    switch (type) {
        case LLAISYS_DTYPE_F32:
            rope_kernel<float><<<grid_size, block_size>>>(
                reinterpret_cast<float*>(out),
                reinterpret_cast<const float*>(in),
                pos_ids, theta, seqlen, nhead, d);
            break;
        case LLAISYS_DTYPE_F16:
            rope_kernel<__half><<<grid_size, block_size>>>(
                reinterpret_cast<__half*>(out),
                reinterpret_cast<const __half*>(in),
                pos_ids, theta, seqlen, nhead, d);
            break;
        case LLAISYS_DTYPE_BF16:
            rope_kernel<__mt_bfloat16><<<grid_size, block_size>>>(
                reinterpret_cast<__mt_bfloat16*>(out),
                reinterpret_cast<const __mt_bfloat16*>(in),
                pos_ids, theta, seqlen, nhead, d);
            break;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::musa
