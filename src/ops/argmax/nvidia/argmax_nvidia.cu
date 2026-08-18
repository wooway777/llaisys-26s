#include "argmax_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// ① 每 block 归约自己负责的一段，写出局部最大值/下标（严格大于，与 CPU 版一致的选大逻辑）
template <typename T>
__global__ void argmax_partial_kernel(const T *v, float *partial_val, int64_t *partial_idx, size_t numel) {
    size_t block = blockIdx.x;
    size_t start = block * blockDim.x;
    size_t end = min(start + blockDim.x, numel);
    float max_v = -INFINITY;
    int64_t max_i = -1;
    for (size_t i = start; i < end; i++) {
        float f = (float)v[i];
        if (f > max_v) { max_v = f; max_i = (int64_t)i; }
    }
    partial_val[block] = max_v;
    partial_idx[block] = max_i;
}

// ② 单 block 归约所有局部结果，得到全局最大，直接写进输出张量
template <typename T>
__global__ void argmax_reduce_kernel(const float *partial_val, const int64_t *partial_idx,
                                     T *max_val, int64_t *max_idx, size_t blocks_total) {
    if (threadIdx.x != 0) return;
    float max_v = -INFINITY;
    int64_t max_i = -1;
    for (size_t b = 0; b < blocks_total; b++) {
        if (partial_val[b] > max_v) { max_v = partial_val[b]; max_i = partial_idx[b]; }
    }
    *max_idx = max_i;
    *max_val = (T)max_v;
}

template <typename T>
void argmax_launch(const std::byte *vals, std::byte *max_val, int64_t *max_idx, size_t numel, cudaStream_t stream) {
    int blocks, threads;
    config(numel, blocks, threads);
    // 临时缓冲：每块一个 (局部最大值, 局部下标)
    float *pval;
    int64_t *pidx;
    CUDA_CHECK(cudaMalloc(&pval, blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&pidx, blocks * sizeof(int64_t)));
    argmax_partial_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const T *>(vals), pval, pidx, numel);
    argmax_reduce_kernel<T><<<1, 1, 0, stream>>>(pval, pidx, reinterpret_cast<T *>(max_val), max_idx, (size_t)blocks);
    CUDA_CHECK(cudaGetLastError());   // 抓 kernel 启动错误
    CUDA_CHECK(cudaFree(pval));
    CUDA_CHECK(cudaFree(pidx));
}

} // namespace

void argmax(int64_t *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t numel, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, argmax_launch, vals, max_val, max_idx, numel, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia
