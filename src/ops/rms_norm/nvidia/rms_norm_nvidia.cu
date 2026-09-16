#include "rms_norm_nvidia.cuh"

#include "../../nvidia_common.cuh"

#include <cstdint>

// One block per row: block-reduce sum of squares, then normalize the row.
template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight, size_t dim, float eps) {
    __shared__ float s_partial[256];

    const size_t row = blockIdx.x;
    const T *x = in + row * dim;
    T *y = out + row * dim;

    float ss = 0.0f;
    for (size_t j = threadIdx.x; j < dim; j += blockDim.x) {
        const float v = llaisys::ops::nvidia::to_f32(x[j]);
        ss += v * v;
    }
    s_partial[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_partial[threadIdx.x] += s_partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv_rms = 1.0f / sqrtf(s_partial[0] / static_cast<float>(dim) + eps);

    for (size_t j = threadIdx.x; j < dim; j += blockDim.x) {
        y[j] = llaisys::ops::nvidia::from_f32<T>(
            llaisys::ops::nvidia::to_f32(weight[j]) * llaisys::ops::nvidia::to_f32(x[j]) * inv_rms);
    }
}

namespace llaisys::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t dtype, size_t num_rows, size_t dim, float eps) {
    const int block = 256;
    const int grid = static_cast<int>(num_rows);
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        rms_norm_kernel<float><<<grid, block>>>(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                                                reinterpret_cast<const float *>(weight), dim, eps);
        return;
    case LLAISYS_DTYPE_F16:
        rms_norm_kernel<fp16_t><<<grid, block>>>(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
                                                 reinterpret_cast<const fp16_t *>(weight), dim, eps);
        return;
    case LLAISYS_DTYPE_BF16:
        rms_norm_kernel<bf16_t><<<grid, block>>>(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
                                                 reinterpret_cast<const bf16_t *>(weight), dim, eps);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::nvidia
