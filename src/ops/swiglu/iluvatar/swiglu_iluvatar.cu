#include "swiglu_iluvatar.hpp"

#include "../../../device/iluvatar/iluvatar_check.hpp"
#include "../../../utils.hpp"
#include "../../iluvatar/iluvatar_common.cuh"

#include <cuda_runtime.h>

namespace llaisys::ops::iluvatar {

// One element per thread. silu(g) = g / (1 + exp(-g)); exp via the
// double-precision wrapper is bit-identical to the CPU's std::exp (glibc).
// The division and multiply are IEEE correctly rounded, matching the host.
template <typename T>
__global__ void swiglu_kernel(T *out, const T *gate, const T *up, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        float g = to_f32(gate[i]);
        float u = to_f32(up[i]);
        float silu = g / (1.f + expf_host(-g));
        out[i] = from_f32<T>(u * silu);
    }
}

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t type, size_t numel) {
    if (numel == 0) {
        return;
    }
    const int threads = 256;
    const int blocks = (numel + threads - 1) / threads;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out),
                                           reinterpret_cast<const float *>(gate),
                                           reinterpret_cast<const float *>(up), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                           reinterpret_cast<const llaisys::bf16_t *>(gate),
                                           reinterpret_cast<const llaisys::bf16_t *>(up), numel);
        break;
    case LLAISYS_DTYPE_F16:
        swiglu_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                           reinterpret_cast<const llaisys::fp16_t *>(gate),
                                           reinterpret_cast<const llaisys::fp16_t *>(up), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CHECK_ILUVATAR(cudaGetLastError());
    CHECK_ILUVATAR(cudaStreamSynchronize(0));
}

} // namespace llaisys::ops::iluvatar
