#include "add_iluvatar.hpp"

#include "../../../device/iluvatar/iluvatar_check.hpp"
#include "../../../utils.hpp"
#include "../../iluvatar/iluvatar_common.cuh"

#include <cuda_runtime.h>

namespace llaisys::ops::iluvatar {

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        c[i] = from_f32<T>(to_f32(a[i]) + to_f32(b[i]));
    }
}

void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    if (numel == 0) {
        return;
    }
    const int threads = 256;
    const int blocks = (numel + threads - 1) / threads;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(c),
                                        reinterpret_cast<const float *>(a),
                                        reinterpret_cast<const float *>(b), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(c),
                                        reinterpret_cast<const llaisys::bf16_t *>(a),
                                        reinterpret_cast<const llaisys::bf16_t *>(b), numel);
        break;
    case LLAISYS_DTYPE_F16:
        add_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(c),
                                        reinterpret_cast<const llaisys::fp16_t *>(a),
                                        reinterpret_cast<const llaisys::fp16_t *>(b), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
    CHECK_ILUVATAR(cudaGetLastError());
    CHECK_ILUVATAR(cudaStreamSynchronize(0));
}

} // namespace llaisys::ops::iluvatar
