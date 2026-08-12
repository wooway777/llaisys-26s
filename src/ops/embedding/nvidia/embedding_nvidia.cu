#include "embedding_nvidia.hpp"
#include "../../nvidia_common.hpp"

namespace llaisys::ops::nvidia {
namespace {

// 核函数：每个线程算一个输出元素 out[row][col] = weight[idx[row]][col]
// 本质是查表行拷贝，纯搬数据，无需数学运算
template <typename T>
__global__ void embedding_kernel(const int64_t *idx, const T *weight, T *out, size_t M, size_t D) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;   // 展平下标
    if (i < M * D) {
        size_t row = i / D, col = i % D;
        out[i] = weight[idx[row] * D + col];
    }
}

template <typename T>
void embedding_launch(std::byte *out, const std::byte *index, const std::byte *weight, size_t M, size_t D, cudaStream_t stream) {
    int blocks, threads;
    config(M * D, blocks, threads);
    embedding_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const int64_t *>(index),
                                                     reinterpret_cast<const T *>(weight),
                                                     reinterpret_cast<T *>(out), M, D);
}

} // namespace

void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t M, size_t D, llaisysStream_t stream) {
    NVIDIA_DISPATCH(type, embedding_launch, out, index, weight, M, D, (cudaStream_t)stream);
}

} // namespace llaisys::ops::nvidia
