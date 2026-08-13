#include "linear_nvidia.hpp"

#include "../../../device/nvidia/cuda_check.hpp"
#include "../../../utils.hpp"
#include "../../nvidia/nvidia_common.cuh"

#include <cuda_runtime.h>

namespace llaisys::ops::nvidia {

// One thread per output element (m, n). Accumulates in float32 sequentially
// over K, exactly like the CPU kernel. With `--fmad=false` each mul+add is a
// separate IEEE rounded operation, identical to the host (gcc, no FMA).
template <typename T>
__global__ void linear_kernel(T *out, const T *in, const T *weight, const T *bias,
                              size_t M, size_t K, size_t N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = M * N;
    if (idx >= total) {
        return;
    }
    size_t m = idx / N;
    size_t n = idx % N;
    const T *x = in + m * K;
    const T *w = weight + n * K;
    float acc = 0.f;
    for (size_t k = 0; k < K; k++) {
        acc += to_f32(x[k]) * to_f32(w[k]);
    }
    if (bias != nullptr) {
        acc += to_f32(bias[n]);
    }
    out[idx] = from_f32<T>(acc);
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t type, size_t M, size_t K, size_t N) {
    size_t total = M * N;
    if (total == 0) {
        return;
    }
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                           reinterpret_cast<const float *>(in),
                                           reinterpret_cast<const float *>(weight),
                                           reinterpret_cast<const float *>(bias), M, K, N);
        break;
    case LLAISYS_DTYPE_BF16:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                           reinterpret_cast<const llaisys::bf16_t *>(in),
                                           reinterpret_cast<const llaisys::bf16_t *>(weight),
                                           reinterpret_cast<const llaisys::bf16_t *>(bias), M, K, N);
        break;
    case LLAISYS_DTYPE_F16:
        linear_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                           reinterpret_cast<const llaisys::fp16_t *>(in),
                                           reinterpret_cast<const llaisys::fp16_t *>(weight),
                                           reinterpret_cast<const llaisys::fp16_t *>(bias), M, K, N);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(0));
}

} // namespace llaisys::ops::nvidia
