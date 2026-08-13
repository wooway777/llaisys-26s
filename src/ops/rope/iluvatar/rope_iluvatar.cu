#include "rope_iluvatar.hpp"

#include "../../../device/iluvatar/iluvatar_check.hpp"
#include "../../../utils.hpp"
#include "../../iluvatar/iluvatar_common.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace llaisys::ops::iluvatar {

// One thread per (seq, head, half-dim) element. cos/sin are NOT computed on the
// device: glibc's cosf/sinf are not correctly rounded, so the device double
// wrappers differ from them by 1 ulp on ~1% of inputs. Instead the launcher
// computes the full [seqlen][half] cos/sin table on the host with glibc
// cosf/sinf (bit-identical to the CPU reference) and uploads it.
template <typename T>
__global__ void rope_kernel(T *out, const T *in,
                            const float *cos_tab, const float *sin_tab,
                            size_t seqlen, size_t nhead, size_t d, size_t half) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seqlen * nhead * half;
    if (idx >= total) {
        return;
    }
    size_t j = idx % half;
    size_t i = idx / half;
    size_t h = i % nhead;
    size_t s = i / nhead;

    const T *xh = in + (s * nhead + h) * d;
    T *yh = out + (s * nhead + h) * d;

    float c = cos_tab[s * half + j];
    float sn = sin_tab[s * half + j];
    float a = to_f32(xh[j]);
    float b = to_f32(xh[j + half]);
    float ap = a * c - b * sn;
    float bp = b * c + a * sn;
    yh[j] = from_f32<T>(ap);
    yh[j + half] = from_f32<T>(bp);
}

void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids,
          llaisysDataType_t type, size_t seqlen, size_t nhead, size_t d, float theta) {
    size_t half = d / 2;
    size_t total = seqlen * nhead * half;
    if (total == 0) {
        return;
    }

    // den[j] = theta^(2j/d) in float32 with glibc powf (bit-identical to the CPU).
    std::vector<float> den(half);
    for (size_t j = 0; j < half; j++) {
        float exponent = (2.0f * static_cast<float>(j)) / static_cast<float>(d);
        den[j] = powf(theta, exponent);
    }

    // Fetch pos_ids back to the host, then evaluate phi = pos/den and the
    // rotation trig exactly as the CPU reference does (glibc cosf/sinf).
    std::vector<int64_t> pos(seqlen);
    CHECK_ILUVATAR(cudaMemcpy(pos.data(), pos_ids, seqlen * sizeof(int64_t),
                              cudaMemcpyDeviceToHost));

    std::vector<float> cos_tab(seqlen * half);
    std::vector<float> sin_tab(seqlen * half);
    for (size_t s = 0; s < seqlen; s++) {
        float p = static_cast<float>(pos[s]);
        for (size_t j = 0; j < half; j++) {
            float phi = p / den[j];
            cos_tab[s * half + j] = cosf(phi);
            sin_tab[s * half + j] = sinf(phi);
        }
    }

    float *d_cos = nullptr;
    float *d_sin = nullptr;
    CHECK_ILUVATAR(cudaMalloc(&d_cos, seqlen * half * sizeof(float)));
    CHECK_ILUVATAR(cudaMalloc(&d_sin, seqlen * half * sizeof(float)));
    CHECK_ILUVATAR(cudaMemcpy(d_cos, cos_tab.data(), seqlen * half * sizeof(float),
                              cudaMemcpyHostToDevice));
    CHECK_ILUVATAR(cudaMemcpy(d_sin, sin_tab.data(), seqlen * half * sizeof(float),
                              cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                         reinterpret_cast<const float *>(in),
                                         d_cos, d_sin, seqlen, nhead, d, half);
        break;
    case LLAISYS_DTYPE_BF16:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                         reinterpret_cast<const llaisys::bf16_t *>(in),
                                         d_cos, d_sin, seqlen, nhead, d, half);
        break;
    case LLAISYS_DTYPE_F16:
        rope_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                         reinterpret_cast<const llaisys::fp16_t *>(in),
                                         d_cos, d_sin, seqlen, nhead, d, half);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CHECK_ILUVATAR(cudaGetLastError());
    CHECK_ILUVATAR(cudaStreamSynchronize(0));

    CHECK_ILUVATAR(cudaFree(d_cos));
    CHECK_ILUVATAR(cudaFree(d_sin));
}

} // namespace llaisys::ops::iluvatar
