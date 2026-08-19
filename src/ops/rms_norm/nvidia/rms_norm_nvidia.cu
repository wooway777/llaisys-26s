#include "rms_norm_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>

// 每行一个 block：先归约平方和，再归一化
template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight,
                                size_t rows, size_t row_size, float eps) {
    size_t row = blockIdx.x;
    if (row >= rows)
        return;
    const T *in_row = in + row * row_size;
    T *out_row = out + row * row_size;

    // pass 1: 平方和（block 归约）
    float local = 0.0f;
    for (size_t j = threadIdx.x; j < row_size; j += blockDim.x) {
        float v = llaisys::ops::nvidia::to_float(in_row[j]);
        local += v * v;
    }
    __shared__ float ssum[256];
    ssum[threadIdx.x] = local;
    __syncthreads();
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float rms = rsqrtf(ssum[0] / row_size + eps);

    // pass 2: 归一化
    for (size_t j = threadIdx.x; j < row_size; j += blockDim.x) {
        float w = llaisys::ops::nvidia::to_float(weight[j]);
        out_row[j] = llaisys::ops::nvidia::from_float<T>(llaisys::ops::nvidia::to_float(in_row[j]) * rms * w);
    }
}

namespace llaisys::ops::nvidia {

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t type, size_t rows, size_t row_size, float eps) {
    const size_t block = 256;
    switch (type) {
    case LLAISYS_DTYPE_F32:
        rms_norm_kernel<<<rows, block>>>(reinterpret_cast<float *>(out),
                                         reinterpret_cast<const float *>(in),
                                         reinterpret_cast<const float *>(weight),
                                         rows, row_size, eps);
        return;
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<<<rows, block>>>(reinterpret_cast<llaisys::bf16_t *>(out),
                                         reinterpret_cast<const llaisys::bf16_t *>(in),
                                         reinterpret_cast<const llaisys::bf16_t *>(weight),
                                         rows, row_size, eps);
        return;
    case LLAISYS_DTYPE_F16:
        rms_norm_kernel<<<rows, block>>>(reinterpret_cast<llaisys::fp16_t *>(out),
                                         reinterpret_cast<const llaisys::fp16_t *>(in),
                                         reinterpret_cast<const llaisys::fp16_t *>(weight),
                                         rows, row_size, eps);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
