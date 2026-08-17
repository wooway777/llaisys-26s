#include "rms_norm_cuda.hpp"

#include "../../../device/nvidia/cuda_common.cuh"
#include "../../../utils.hpp"

namespace llaisys::ops::nvidia {

namespace {
constexpr int kThreads = 256;

// One block per row. The reduction reproduces the CPU kernel's dtype-preserving
// chain (square in target dtype, mean, eps add, rsqrt) so low-precision results
// match bit-for-bit instead of merely being close.
template <typename T>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight,
                                size_t rows, size_t width, float eps) {
    const size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const T *in_row = in + row * width;
    T *out_row = out + row * width;

    __shared__ float s_reduce[kThreads];
    float local = 0.0f;
    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = llaisys::device::nvidia::to_float<T>(in_row[col]);
        const T squared = llaisys::device::nvidia::from_float<T>(value * value);
        local += llaisys::device::nvidia::to_float<T>(squared);
    }

    s_reduce[threadIdx.x] = local;
    __syncthreads();
    for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const T mean = llaisys::device::nvidia::from_float<T>(s_reduce[0] / static_cast<float>(width));
        const T adjusted_mean =
            llaisys::device::nvidia::from_float<T>(llaisys::device::nvidia::to_float<T>(mean) + eps);
        const T inv_rms = llaisys::device::nvidia::from_float<T>(
            1.0f / sqrtf(llaisys::device::nvidia::to_float<T>(adjusted_mean)));
        s_reduce[0] = llaisys::device::nvidia::to_float<T>(inv_rms);
    }
    __syncthreads();

    const float inv_rms = s_reduce[0];
    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
        const float value = llaisys::device::nvidia::to_float<T>(in_row[col]);
        const T normalized = llaisys::device::nvidia::from_float<T>(value * inv_rms);
        out_row[col] = llaisys::device::nvidia::from_float<T>(
            llaisys::device::nvidia::to_float<T>(normalized) * llaisys::device::nvidia::to_float<T>(weight[col]));
    }
}

template <typename T>
void launch_rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
                     size_t rows, size_t width, float eps) {
    rms_norm_kernel<T><<<rows, kThreads>>>(reinterpret_cast<T *>(out),
                                           reinterpret_cast<const T *>(in),
                                           reinterpret_cast<const T *>(weight),
                                           rows, width, eps);
    llaisys::device::nvidia::check_cuda_launch("rms_norm");
}
} // namespace

void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              llaisysDataType_t dtype, size_t rows, size_t width, float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return launch_rms_norm<float>(out, in, weight, rows, width, eps);
    case LLAISYS_DTYPE_BF16:
        return launch_rms_norm<llaisys::bf16_t>(out, in, weight, rows, width, eps);
    case LLAISYS_DTYPE_F16:
        return launch_rms_norm<llaisys::fp16_t>(out, in, weight, rows, width, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
