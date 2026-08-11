#include "rms_norm_nvidia.hpp"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>

namespace llaisys::ops::nvidia {

template<typename T>
__global__ void rms_norm_kernel(T* out, const T* in, const T* weight, float eps, size_t batch, size_t dim) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;
    extern __shared__ float shared_sum[];

    float sum = 0.0f;
    for (int i = tid; i < dim; i += block_size) {
        float val = static_cast<float>(in[bid * dim + i]);
        sum += val * val;
    }
    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    float rms = sqrtf(shared_sum[0] / static_cast<float>(dim) + eps);

    for (int i = tid; i < dim; i += block_size) {
        float val = static_cast<float>(in[bid * dim + i]);
        float w = static_cast<float>(weight[i]);
        out[bid * dim + i] = static_cast<T>(w * val / rms);
    }
}

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, float eps, llaisysDataType_t type, size_t batch, size_t dim) {
    if (batch == 0 || dim == 0) return;

    int block_size = (dim < 256) ? dim : 256;
    dim3 grid(batch);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);

    switch (type) {
        case LLAISYS_DTYPE_F32:
            rms_norm_kernel<<<grid, block, shared_mem>>>(
                reinterpret_cast<float*>(out),
                reinterpret_cast<const float*>(in),
                reinterpret_cast<const float*>(weight),
                eps, batch, dim);
            break;
        case LLAISYS_DTYPE_F16:
            rms_norm_kernel<<<grid, block, shared_mem>>>(
                reinterpret_cast<__half*>(out),
                reinterpret_cast<const __half*>(in),
                reinterpret_cast<const __half*>(weight),
                eps, batch, dim);
            break;
        case LLAISYS_DTYPE_BF16:
            rms_norm_kernel<<<grid, block, shared_mem>>>(
                reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<const __nv_bfloat16*>(in),
                reinterpret_cast<const __nv_bfloat16*>(weight),
                eps, batch, dim);
            break;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia