#include "argmax_nvidia.hpp"

#include "../../nvidia/nvidia_common.cuh"

#include <cmath>

namespace {
template <typename T>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    extern __shared__ unsigned char shared_memory[];
    auto *values = reinterpret_cast<float *>(shared_memory);
    auto *indices = reinterpret_cast<size_t *>(values + blockDim.x);
    const unsigned int tid = threadIdx.x;
    float best_value = -INFINITY;
    size_t best_index = 0;
    for (size_t i = tid; i < numel; i += blockDim.x) {
        const float value = llaisys::ops::nvidia::detail::to_float(vals[i]);
        if (value > best_value) {
            best_value = value;
            best_index = i;
        }
    }
    values[tid] = best_value;
    indices[tid] = best_index;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && (values[tid + stride] > values[tid] ||
            (values[tid + stride] == values[tid] && indices[tid + stride] < indices[tid]))) {
            values[tid] = values[tid + stride];
            indices[tid] = indices[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        max_idx[0] = static_cast<int64_t>(indices[0]);
        max_val[0] = llaisys::ops::nvidia::detail::from_float<T>(values[0]);
    }
}

template <typename T>
void launch(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    constexpr int threads = 256;
    const size_t shared_bytes = threads * (sizeof(float) + sizeof(size_t));
    argmax_kernel<<<1, threads, shared_bytes>>>(max_idx, max_val, vals, numel);
}
} // namespace

namespace llaisys::ops::nvidia {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t dtype, size_t numel) {
    auto *output_index = reinterpret_cast<int64_t *>(max_idx);
    switch (dtype) {
    case LLAISYS_DTYPE_F32: launch(output_index, reinterpret_cast<float *>(max_val), reinterpret_cast<const float *>(vals), numel); break;
    case LLAISYS_DTYPE_F16: launch(output_index, reinterpret_cast<__half *>(max_val), reinterpret_cast<const __half *>(vals), numel); break;
    case LLAISYS_DTYPE_BF16: launch(output_index, reinterpret_cast<__nv_bfloat16 *>(max_val), reinterpret_cast<const __nv_bfloat16 *>(vals), numel); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    detail::check_launch("argmax kernel launch");
}
} // namespace llaisys::ops::nvidia
