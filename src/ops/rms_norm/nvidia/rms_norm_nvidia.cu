#include "rms_norm_nvidia.hpp"
#include "../../nvidia_common.cuh"

#include <stdexcept>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void rms_norm_kernel(const T *in, const T *weight, T *out, size_t row, size_t col, float eps) {
    size_t i = blockIdx.x;
    __shared__ float s_sum[256];
    size_t tid = threadIdx.x;

    float local_sum = 0.0f;
    for (size_t j = tid; j < col; j += blockDim.x) {
        float v = Caster<T>::to(in[i * col + j]);
        local_sum += v * v;
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    float rms = rsqrtf(s_sum[0] / col + eps);

    for (size_t j = tid; j < col; j += blockDim.x) {
        float v = Caster<T>::to(in[i * col + j]);
        float w = Caster<T>::to(weight[j]);
        out[i * col + j] = Caster<T>::from(v * rms * w);
    }
}

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight, llaisysDataType_t type, size_t row, size_t col, float eps) {
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>(row);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        rms_norm_kernel<<<blocks, threads>>>(reinterpret_cast<const float *>(in),
                                             reinterpret_cast<const float *>(weight),
                                             reinterpret_cast<float *>(out), row, col, eps);
        break;
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<<<blocks, threads>>>(reinterpret_cast<const __nv_bfloat16 *>(in),
                                             reinterpret_cast<const __nv_bfloat16 *>(weight),
                                             reinterpret_cast<__nv_bfloat16 *>(out), row, col, eps);
        break;
    case LLAISYS_DTYPE_F16:
        rms_norm_kernel<<<blocks, threads>>>(reinterpret_cast<const __half *>(in),
                                             reinterpret_cast<const __half *>(weight),
                                             reinterpret_cast<__half *>(out), row, col, eps);
        break;
    default:
        throw std::runtime_error("Unsupported data type for nvidia rms_norm");
    }
}

}
