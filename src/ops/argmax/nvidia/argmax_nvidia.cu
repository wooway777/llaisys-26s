#include "argmax_nvidia.hpp"

#include "../../../device/nvidia/nvidia_common.cuh"

#include <cmath>

#define ARGMAX_BLOCK_SIZE 256

// Tree reduction argmax within a single block.
// Each thread first reduces its strided elements locally, then the block
// reduces per-thread results via a tree in shared memory.
// Strict '>' comparison keeps the first occurrence of the maximum (PyTorch semantics).
template <typename VT, typename IT>
__global__ void argmaxKernel(IT *max_idx, VT *max_val, const VT *vals, size_t size) {
    __shared__ float s_val[ARGMAX_BLOCK_SIZE];
    __shared__ size_t s_idx[ARGMAX_BLOCK_SIZE];

    size_t tid = threadIdx.x;

    // Local reduction over strided elements.
    float best = -INFINITY;
    size_t best_idx = 0;
    for (size_t i = tid; i < size; i += ARGMAX_BLOCK_SIZE) {
        float v = toFloat(vals[i]);
        if (v > best) {
            best = v;
            best_idx = i;
        }
    }
    s_val[tid] = best;
    s_idx[tid] = best_idx;
    __syncthreads();

    // Tree reduction. Lower-indexed threads hold earlier elements, and we only
    // replace on strict greater, so the first maximum is preserved.
    for (size_t stride = ARGMAX_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        max_val[0] = fromFloat<VT>(s_val[0]);
        max_idx[0] = static_cast<IT>(s_idx[0]);
    }
}

template <typename VT>
static void launchArgmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t idx_type,
                         size_t size) {
    if (idx_type == LLAISYS_DTYPE_U32) {
        argmaxKernel<VT, uint32_t><<<1, ARGMAX_BLOCK_SIZE>>>(reinterpret_cast<uint32_t *>(max_idx),
                                                             reinterpret_cast<VT *>(max_val),
                                                             reinterpret_cast<const VT *>(vals), size);
    } else {
        argmaxKernel<VT, uint64_t><<<1, ARGMAX_BLOCK_SIZE>>>(reinterpret_cast<uint64_t *>(max_idx),
                                                             reinterpret_cast<VT *>(max_val),
                                                             reinterpret_cast<const VT *>(vals), size);
    }
}

namespace llaisys::ops::nvidia {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t val_type,
            llaisysDataType_t idx_type, size_t size) {
    switch (val_type) {
    case LLAISYS_DTYPE_F32:
        launchArgmax<float>(max_idx, max_val, vals, idx_type, size);
        break;
    case LLAISYS_DTYPE_BF16:
        launchArgmax<__nv_bfloat16>(max_idx, max_val, vals, idx_type, size);
        break;
    case LLAISYS_DTYPE_F16:
        launchArgmax<__half>(max_idx, max_val, vals, idx_type, size);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(val_type);
    }
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());
}
} // namespace llaisys::ops::nvidia
