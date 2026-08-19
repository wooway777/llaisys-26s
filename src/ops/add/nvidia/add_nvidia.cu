#include "add_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

template <typename T>
__global__ void add_kernel(T *c, const T *a, const T *b, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = llaisys::ops::nvidia::to_float(a[i]);
        float y = llaisys::ops::nvidia::to_float(b[i]);
        c[i] = llaisys::ops::nvidia::from_float<T>(x + y);
    }
}

namespace llaisys::ops::nvidia {
void add(std::byte *c, const std::byte *a, const std::byte *b, llaisysDataType_t type, size_t numel) {
    size_t block = 256;
    size_t grid = (numel + block - 1) / block;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        add_kernel<<<grid, block>>>(reinterpret_cast<float *>(c),
                                    reinterpret_cast<const float *>(a),
                                    reinterpret_cast<const float *>(b), numel);
        return;
    case LLAISYS_DTYPE_BF16:
        add_kernel<<<grid, block>>>(reinterpret_cast<llaisys::bf16_t *>(c),
                                    reinterpret_cast<const llaisys::bf16_t *>(a),
                                    reinterpret_cast<const llaisys::bf16_t *>(b), numel);
        return;
    case LLAISYS_DTYPE_F16:
        add_kernel<<<grid, block>>>(reinterpret_cast<llaisys::fp16_t *>(c),
                                    reinterpret_cast<const llaisys::fp16_t *>(a),
                                    reinterpret_cast<const llaisys::fp16_t *>(b), numel);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
