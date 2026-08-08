#include "argmax_nvidia.hpp"
#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

// 单 block 归约 kernel:适用于小输入。零额外缓冲、零第二个 kernel,
// 避免小数据量下两阶段方案的固定开销。
template <typename T>
__global__ void argmax_single_kernel(const T *vals, size_t n, int64_t *out_idx, T *out_val) {
    float local_max = -CUDART_INF_F;
    int64_t local_idx = -1;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = llaisys::ops::nvidia::to_float(vals[i]);
        if (v > local_max) {
            local_max = v;
            local_idx = static_cast<int64_t>(i);
        }
    }

    // block 归约(shared memory)
    extern __shared__ float smax[];
    int64_t *sidx = reinterpret_cast<int64_t *>(smax + blockDim.x);
    smax[threadIdx.x] = local_max;
    sidx[threadIdx.x] = local_idx;
    __syncthreads();
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (smax[threadIdx.x + s] > smax[threadIdx.x]) {
                smax[threadIdx.x] = smax[threadIdx.x + s];
                sidx[threadIdx.x] = sidx[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_idx[0] = sidx[0];
        out_val[0] = vals[sidx[0]];
    }
}

// 阶段 1:每个 block 归约出一组 (val, idx),写入 partial 数组
template <typename T>
__global__ void argmax_partial_kernel(const T *vals, size_t n, float *part_val, int64_t *part_idx, size_t nblocks) {
    size_t block_id = blockIdx.x;
    size_t tid = threadIdx.x;
    size_t start = block_id * blockDim.x;
    size_t end = min(start + blockDim.x, n);

    float local_max = -CUDART_INF_F;
    int64_t local_idx = -1;
    for (size_t i = start + tid; i < end; i += blockDim.x) {
        float v = llaisys::ops::nvidia::to_float(vals[i]);
        if (v > local_max) {
            local_max = v;
            local_idx = static_cast<int64_t>(i);
        }
    }

    // block 归约(shared memory)
    extern __shared__ float smax[];
    int64_t *sidx = reinterpret_cast<int64_t *>(smax + blockDim.x);
    smax[tid] = local_max;
    sidx[tid] = local_idx;
    __syncthreads();
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (smax[tid + s] > smax[tid]) {
                smax[tid] = smax[tid + s];
                sidx[tid] = sidx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_val[block_id] = smax[0];
        part_idx[block_id] = sidx[0];
    }
}

// 阶段 2:单 block 合并 partial
template <typename T>
__global__ void argmax_final_kernel(const T *vals, float *part_val, int64_t *part_idx,
                                    size_t nblocks, int64_t *out_idx, T *out_val) {
    float local_max = -CUDART_INF_F;
    int64_t local_idx = -1;
    for (size_t i = threadIdx.x; i < nblocks; i += blockDim.x) {
        if (part_val[i] > local_max) {
            local_max = part_val[i];
            local_idx = part_idx[i];
        }
    }
    extern __shared__ float smax[];
    int64_t *sidx = reinterpret_cast<int64_t *>(smax + blockDim.x);
    smax[threadIdx.x] = local_max;
    sidx[threadIdx.x] = local_idx;
    __syncthreads();
    for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (smax[threadIdx.x + s] > smax[threadIdx.x]) {
                smax[threadIdx.x] = smax[threadIdx.x + s];
                sidx[threadIdx.x] = sidx[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_idx[0] = sidx[0];
        out_val[0] = vals[sidx[0]];
    }
}

namespace {

// numel <= kSingleBlockMaxNumel 时用单 block 路径:单 kernel、零分配,是
// 最常用的路径(模型 vocab 尺寸 ~数千到几万,远小于该阈值),且无全局状态,
// 天然线程安全(多线程/多流并发调用互不干扰)。
constexpr size_t kSingleBlockMaxNumel = 1 << 20; // 1048576

} // namespace

namespace llaisys::ops::nvidia {

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t type, size_t numel) {
    const size_t block = 256;
    const size_t nblocks = (numel + block - 1) / block;
    const size_t shared = block * (sizeof(float) + sizeof(int64_t));

    auto *out_idx = reinterpret_cast<int64_t *>(max_idx);

    // 小输入:单 block 归约,一次 launch,零分配
    if (numel <= kSingleBlockMaxNumel) {
        switch (type) {
        case LLAISYS_DTYPE_F32:
            argmax_single_kernel<<<1, block, shared>>>(reinterpret_cast<const float *>(vals), numel, out_idx,
                                                       reinterpret_cast<float *>(max_val));
            return;
        case LLAISYS_DTYPE_BF16:
            argmax_single_kernel<<<1, block, shared>>>(reinterpret_cast<const llaisys::bf16_t *>(vals), numel, out_idx,
                                                       reinterpret_cast<llaisys::bf16_t *>(max_val));
            return;
        case LLAISYS_DTYPE_F16:
            argmax_single_kernel<<<1, block, shared>>>(reinterpret_cast<const llaisys::fp16_t *>(vals), numel, out_idx,
                                                       reinterpret_cast<llaisys::fp16_t *>(max_val));
            return;
        default:
            EXCEPTION_UNSUPPORTED_DATATYPE(type);
        }
    }

    // 大输入:两阶段。此处数据量本身很大,kernel 耗时在几十 μs 量级,
    // 每次调用临时分配 partial 缓冲的开销占比可忽略,同时避免全局
    // 持久缓冲带来的多线程/多设备竞态。
    float *part_val = nullptr;
    int64_t *part_idx = nullptr;
    cudaMalloc(&part_val, nblocks * sizeof(float));
    cudaMalloc(&part_idx, nblocks * sizeof(int64_t));

    switch (type) {
    case LLAISYS_DTYPE_F32:
        argmax_partial_kernel<<<nblocks, block, shared>>>(reinterpret_cast<const float *>(vals), numel, part_val, part_idx, nblocks);
        argmax_final_kernel<<<1, block, shared>>>(reinterpret_cast<const float *>(vals), part_val, part_idx, nblocks,
                                                  out_idx, reinterpret_cast<float *>(max_val));
        break;
    case LLAISYS_DTYPE_BF16:
        argmax_partial_kernel<<<nblocks, block, shared>>>(reinterpret_cast<const llaisys::bf16_t *>(vals), numel, part_val, part_idx, nblocks);
        argmax_final_kernel<<<1, block, shared>>>(reinterpret_cast<const llaisys::bf16_t *>(vals), part_val, part_idx, nblocks,
                                                  out_idx, reinterpret_cast<llaisys::bf16_t *>(max_val));
        break;
    case LLAISYS_DTYPE_F16:
        argmax_partial_kernel<<<nblocks, block, shared>>>(reinterpret_cast<const llaisys::fp16_t *>(vals), numel, part_val, part_idx, nblocks);
        argmax_final_kernel<<<1, block, shared>>>(reinterpret_cast<const llaisys::fp16_t *>(vals), part_val, part_idx, nblocks,
                                                  out_idx, reinterpret_cast<llaisys::fp16_t *>(max_val));
        break;
    default:
        cudaFree(part_val);
        cudaFree(part_idx);
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }

    cudaFree(part_val);
    cudaFree(part_idx);
}

} // namespace llaisys::ops::nvidia
