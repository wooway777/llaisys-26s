#include "argmax_nvidia.hpp"

#include "../../../utils.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>

namespace llaisys::ops::nvidia {

constexpr int kArgmaxBlockSize = 256;

template <typename T>
__global__ void argmax_kernel(const T* vals, float* block_max, int64_t* block_idx, size_t numel) {
    extern __shared__ float shared[];
    int64_t* shared_idx = reinterpret_cast<int64_t*>(shared + blockDim.x);

    float local_max = -FLT_MAX;
    int64_t local_idx = -1;
    bool found = false;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel; i += stride) {
        float v = static_cast<float>(vals[i]);
        if (!found || v > local_max) {
            local_max = v;
            local_idx = static_cast<int64_t>(i);
            found = true;
        }
    }

    shared[threadIdx.x] = local_max;
    shared_idx[threadIdx.x] = local_idx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared[threadIdx.x + s] > shared[threadIdx.x]) {
                shared[threadIdx.x] = shared[threadIdx.x + s];
                shared_idx[threadIdx.x] = shared_idx[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        block_max[blockIdx.x] = shared[0];
        block_idx[blockIdx.x] = shared_idx[0];
    }
}

template <typename T>
__global__ void argmax_final_kernel(const float* block_max, const int64_t* block_idx,
                                    T* max_val, int64_t* max_idx, int num_blocks) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    float m = -FLT_MAX;
    int64_t idx = -1;
    for (int i = 0; i < num_blocks; ++i) {
        if (i == 0 || block_max[i] > m) {
            m = block_max[i];
            idx = block_idx[i];
        }
    }
    *max_val = static_cast<T>(m);
    *max_idx = idx;
}

void argmax(std::byte *max_val, std::byte *max_idx, const std::byte *vals, llaisysDataType_t type, size_t numel) {
    if (numel == 0) return;

    switch (type) {
        case LLAISYS_DTYPE_F32: {
            float *d_max_val = reinterpret_cast<float*>(max_val);
            int64_t *d_max_idx = reinterpret_cast<int64_t*>(max_idx);
            const float *d_vals = reinterpret_cast<const float*>(vals);

            size_t num_blocks = (numel + kArgmaxBlockSize - 1) / kArgmaxBlockSize;
            constexpr size_t kMaxBlocks = 1024;
            if (num_blocks > kMaxBlocks) num_blocks = kMaxBlocks;

            float *d_block_max = nullptr;
            int64_t *d_block_idx = nullptr;
            cudaMalloc(&d_block_max, num_blocks * sizeof(float));
            cudaMalloc(&d_block_idx, num_blocks * sizeof(int64_t));

            size_t shared_bytes = kArgmaxBlockSize * (sizeof(float) + sizeof(int64_t));
            argmax_kernel<float><<<static_cast<int>(num_blocks), kArgmaxBlockSize, shared_bytes>>>(
                d_vals, d_block_max, d_block_idx, numel);
            argmax_final_kernel<float><<<1, 1>>>(d_block_max, d_block_idx, d_max_val, d_max_idx,
                                                 static_cast<int>(num_blocks));
            cudaDeviceSynchronize();

            cudaFree(d_block_max);
            cudaFree(d_block_idx);
            break;
        }
        case LLAISYS_DTYPE_F16: {
            __half *d_max_val = reinterpret_cast<__half*>(max_val);
            int64_t *d_max_idx = reinterpret_cast<int64_t*>(max_idx);
            const __half *d_vals = reinterpret_cast<const __half*>(vals);

            size_t num_blocks = (numel + kArgmaxBlockSize - 1) / kArgmaxBlockSize;
            constexpr size_t kMaxBlocks = 1024;
            if (num_blocks > kMaxBlocks) num_blocks = kMaxBlocks;

            float *d_block_max = nullptr;
            int64_t *d_block_idx = nullptr;
            cudaMalloc(&d_block_max, num_blocks * sizeof(float));
            cudaMalloc(&d_block_idx, num_blocks * sizeof(int64_t));

            size_t shared_bytes = kArgmaxBlockSize * (sizeof(float) + sizeof(int64_t));
            argmax_kernel<__half><<<static_cast<int>(num_blocks), kArgmaxBlockSize, shared_bytes>>>(
                d_vals, d_block_max, d_block_idx, numel);
            argmax_final_kernel<__half><<<1, 1>>>(d_block_max, d_block_idx, d_max_val, d_max_idx,
                                                  static_cast<int>(num_blocks));
            cudaDeviceSynchronize();

            cudaFree(d_block_max);
            cudaFree(d_block_idx);
            break;
        }
        case LLAISYS_DTYPE_BF16: {
            __nv_bfloat16 *d_max_val = reinterpret_cast<__nv_bfloat16*>(max_val);
            int64_t *d_max_idx = reinterpret_cast<int64_t*>(max_idx);
            const __nv_bfloat16 *d_vals = reinterpret_cast<const __nv_bfloat16*>(vals);

            size_t num_blocks = (numel + kArgmaxBlockSize - 1) / kArgmaxBlockSize;
            constexpr size_t kMaxBlocks = 1024;
            if (num_blocks > kMaxBlocks) num_blocks = kMaxBlocks;

            float *d_block_max = nullptr;
            int64_t *d_block_idx = nullptr;
            cudaMalloc(&d_block_max, num_blocks * sizeof(float));
            cudaMalloc(&d_block_idx, num_blocks * sizeof(int64_t));

            size_t shared_bytes = kArgmaxBlockSize * (sizeof(float) + sizeof(int64_t));
            argmax_kernel<__nv_bfloat16><<<static_cast<int>(num_blocks), kArgmaxBlockSize, shared_bytes>>>(
                d_vals, d_block_max, d_block_idx, numel);
            argmax_final_kernel<__nv_bfloat16><<<1, 1>>>(d_block_max, d_block_idx, d_max_val, d_max_idx,
                                                         static_cast<int>(num_blocks));
            cudaDeviceSynchronize();

            cudaFree(d_block_max);
            cudaFree(d_block_idx);
            break;
        }
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::nvidia