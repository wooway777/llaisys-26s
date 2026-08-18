#include "argmax_iluvatar.cuh"

#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace {

constexpr unsigned int BLOCK_SIZE = 256;

template <typename T>
__device__ float toFloat(T value) {
    return static_cast<float>(value);
}

template <>
__device__ float toFloat(__half value) {
    return __half2float(value);
}

template <>
__device__ float toFloat(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__global__ void argmaxKernel(
    int64_t *max_idx,
    T *max_val,
    const T *vals,
    size_t numel) {

    __shared__ float shared_values[BLOCK_SIZE];
    __shared__ size_t shared_indices[BLOCK_SIZE];

    const unsigned int thread_id = threadIdx.x;
    const size_t invalid_index = static_cast<size_t>(-1);

    float best_value = -CUDART_INF_F;
    size_t best_index = invalid_index;

    // 每个线程以固定步长处理一部分输入。
    for (size_t index = thread_id;
         index < numel;
         index += blockDim.x) {

        const float value = toFloat(vals[index]);

        // 相同最大值时保留更早出现的索引。
        if (best_index == invalid_index
            || value > best_value
            || (value == best_value && index < best_index)) {

            best_value = value;
            best_index = index;
        }
    }

    shared_values[thread_id] = best_value;
    shared_indices[thread_id] = best_index;

    __syncthreads();

    // 在一个 block 内进行并行归约。
    for (unsigned int offset = BLOCK_SIZE / 2;
         offset > 0;
         offset /= 2) {

        if (thread_id < offset) {
            const float other_value =
                shared_values[thread_id + offset];

            const size_t other_index =
                shared_indices[thread_id + offset];

            const size_t current_index =
                shared_indices[thread_id];

            if (other_index != invalid_index
                && (current_index == invalid_index
                    || other_value > shared_values[thread_id]
                    || (other_value == shared_values[thread_id]
                        && other_index < current_index))) {

                shared_values[thread_id] = other_value;
                shared_indices[thread_id] = other_index;
            }
        }

        __syncthreads();
    }

    if (thread_id == 0) {
        const size_t index = shared_indices[0];

        max_idx[0] = static_cast<int64_t>(index);
        max_val[0] = vals[index];
    }
}

template <typename T>
void launchArgmax(
    std::byte *max_idx,
    std::byte *max_val,
    const std::byte *vals,
    size_t numel) {

    argmaxKernel<T><<<1, BLOCK_SIZE>>>(
        reinterpret_cast<int64_t *>(max_idx),
        reinterpret_cast<T *>(max_val),
        reinterpret_cast<const T *>(vals),
        numel);

    const cudaError_t status = cudaGetLastError();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

} // namespace

namespace llaisys::ops::iluvatar {

void argmax(
    std::byte *max_idx,
    std::byte *max_val,
    const std::byte *vals,
    llaisysDataType_t type,
    size_t numel) {

    ASSERT(
        numel > 0,
        "Argmax: input tensor must not be empty.");

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return launchArgmax<float>(
            max_idx, max_val, vals, numel);

    case LLAISYS_DTYPE_F16:
        return launchArgmax<__half>(
            max_idx, max_val, vals, numel);

    case LLAISYS_DTYPE_BF16:
        return launchArgmax<__nv_bfloat16>(
            max_idx, max_val, vals, numel);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::iluvatar
