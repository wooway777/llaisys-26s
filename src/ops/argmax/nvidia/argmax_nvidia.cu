#include "argmax_nvidia.cuh"
#include "../../../utils.hpp"
#include <cuda_runtime.h>
#include <cfloat>

namespace llaisys::ops::nvidia {

template <typename T>
__global__ void argmax_kernel(int64_t *max_idx, T *max_val, const T *vals, size_t numel,
                               T *partial_vals, int64_t *partial_idxs) {
    extern __shared__ char shared_mem[];
    T *s_vals = reinterpret_cast<T *>(shared_mem);
    int64_t *s_idxs = reinterpret_cast<int64_t *>(s_vals + blockDim.x);

    size_t tid = threadIdx.x;
    size_t gid = blockIdx.x * blockDim.x + tid;

    // Initialize with first value
    T best_val;
    int64_t best_idx;
    if (gid < numel) {
        best_val = vals[gid];
        best_idx = static_cast<int64_t>(gid);
    } else {
        best_val = T();
        best_idx = -1;
    }

    s_vals[tid] = best_val;
    s_idxs[tid] = best_idx;
    __syncthreads();

    // Block-level reduction
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && (tid + s) < blockDim.x) {
            if (s_idxs[tid + s] >= 0 &&
                (s_idxs[tid] < 0 ||
                 llaisys::utils::cast<float>(s_vals[tid + s]) > llaisys::utils::cast<float>(s_vals[tid]))) {
                s_vals[tid] = s_vals[tid + s];
                s_idxs[tid] = s_idxs[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_vals[blockIdx.x] = s_vals[0];
        partial_idxs[blockIdx.x] = s_idxs[0];
    }
}

template <typename T>
void argmax_impl(T *max_val_out, int64_t *max_idx_out, const T *vals, size_t numel) {
    const int threads = 256;
    const int blocks = std::min((numel + threads - 1) / threads, size_t(1024));

    // Allocate temp buffers for partial results
    T *partial_vals;
    int64_t *partial_idxs;
    cudaMalloc(&partial_vals, blocks * sizeof(T));
    cudaMalloc(&partial_idxs, blocks * sizeof(int64_t));

    size_t shared_mem = threads * (sizeof(T) + sizeof(int64_t));
    argmax_kernel<<<blocks, threads, shared_mem>>>(nullptr, nullptr, vals, numel,
                                                     partial_vals, partial_idxs);

    // Final reduction on host for simplicity
    std::vector<T> host_vals(blocks);
    std::vector<int64_t> host_idxs(blocks);
    cudaMemcpy(host_vals.data(), partial_vals, blocks * sizeof(T), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_idxs.data(), partial_idxs, blocks * sizeof(int64_t), cudaMemcpyDeviceToHost);

    cudaFree(partial_vals);
    cudaFree(partial_idxs);

    int64_t best_idx = host_idxs[0];
    float best_val = -FLT_MAX;
    for (int i = 0; i < blocks; i++) {
        if (host_idxs[i] >= 0) {
            float v = llaisys::utils::cast<float>(host_vals[i]);
            if (v > best_val) {
                best_val = v;
                best_idx = host_idxs[i];
            }
        }
    }

    // Write result to device
    cudaMemcpy(max_val_out, &host_vals[best_idx == host_idxs[0] ? 0 : 0], sizeof(T), cudaMemcpyHostToDevice);
    // Find the value on device corresponding to best_idx
    T result_val;
    cudaMemcpy(&result_val, &vals[best_idx], sizeof(T), cudaMemcpyDeviceToHost);
    cudaMemcpy(max_val_out, &result_val, sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(max_idx_out, &best_idx, sizeof(int64_t), cudaMemcpyHostToDevice);
}

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t type, size_t numel) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        argmax_impl(reinterpret_cast<float *>(max_val),
                    reinterpret_cast<int64_t *>(max_idx),
                    reinterpret_cast<const float *>(vals), numel);
        break;
    case LLAISYS_DTYPE_BF16:
        argmax_impl(reinterpret_cast<llaisys::bf16_t *>(max_val),
                    reinterpret_cast<int64_t *>(max_idx),
                    reinterpret_cast<const llaisys::bf16_t *>(vals), numel);
        break;
    case LLAISYS_DTYPE_F16:
        argmax_impl(reinterpret_cast<llaisys::fp16_t *>(max_val),
                    reinterpret_cast<int64_t *>(max_idx),
                    reinterpret_cast<const llaisys::fp16_t *>(vals), numel);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia
