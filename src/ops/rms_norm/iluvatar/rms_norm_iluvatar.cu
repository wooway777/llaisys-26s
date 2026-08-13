#include "rms_norm_iluvatar.hpp"

#include "../../../device/iluvatar/iluvatar_check.hpp"
#include "../../../utils.hpp"
#include "../../iluvatar/iluvatar_common.cuh"

#include <cuda_runtime.h>

namespace llaisys::ops::iluvatar {

// One thread per row. Bit-exact with the CPU kernel: fp32 sum-of-squares,
// then `1.f / sqrtf(mean_sq + eps)`. sqrtf and fp32 division are IEEE
// correctly rounded on both CPU and GPU (verified identical to glibc), so no
// double-precision wrapper is needed here.
template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight, size_t rows,
                                size_t d, float eps) {
    size_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const T *x = in + r * d;
    T *y = out + r * d;
    float sum_sq = 0.f;
    for (size_t i = 0; i < d; i++) {
        float v = to_f32(x[i]);
        sum_sq += v * v;
    }
    float mean_sq = sum_sq / static_cast<float>(d);
    float inv = 1.f / sqrtf(mean_sq + eps);
    for (size_t i = 0; i < d; i++) {
        float v = to_f32(x[i]);
        float w = to_f32(weight[i]);
        y[i] = from_f32<T>(v * inv * w);
    }
}

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t type, size_t rows, size_t d, float eps) {
    if (rows == 0) {
        return;
    }
    const int threads = 256;
    const int blocks = (rows + threads - 1) / threads;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        rms_norm_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                             reinterpret_cast<const float *>(in),
                                             reinterpret_cast<const float *>(weight),
                                             rows, d, eps);
        break;
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                             reinterpret_cast<const llaisys::bf16_t *>(in),
                                             reinterpret_cast<const llaisys::bf16_t *>(weight),
                                             rows, d, eps);
        break;
    case LLAISYS_DTYPE_F16:
        rms_norm_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                             reinterpret_cast<const llaisys::fp16_t *>(in),
                                             reinterpret_cast<const llaisys::fp16_t *>(weight),
                                             rows, d, eps);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CHECK_ILUVATAR(cudaGetLastError());
    CHECK_ILUVATAR(cudaStreamSynchronize(0));
}

} // namespace llaisys::ops::iluvatar
