#include "embedding_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace llaisys::ops::nvidia {

// 每个线程处理一个输出元素 [row, col]
template <typename T>
__global__ void embedding_kernel(T *out, const int64_t *index, const T *weight,
                                 size_t num_index, size_t vocab_size, size_t dim) {
    const size_t total = num_index * dim;
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (; i < total; i += stride) {
        const size_t row = i / dim;
        const size_t col = i % dim;
        T v{};//大模型 embedding 遇到非法 token id（-1、或者 >=vocab_size），标准行为一般是：输出向量置全零，而不是输出脏内存。
        const int64_t idx = index[row];
        if (idx >= 0 && (size_t)idx < vocab_size) {
            v = weight[(size_t)idx * dim + col];
        }
        out[i] = v;
    }
}

void embedding(std::byte *out,
               const std::byte *index,
               const std::byte *weight,
               llaisysDataType_t dtype,
               size_t num_index,
               size_t vocab_size,
               size_t dim) {
    const size_t threads = 256;
    const size_t blocks = 256;
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        embedding_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const float *>(weight),
            num_index, vocab_size, dim);
        break;
    case LLAISYS_DTYPE_BF16:
        embedding_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            num_index, vocab_size, dim);
        break;
    case LLAISYS_DTYPE_F16:
        embedding_kernel<<<dim3(blocks), dim3(threads)>>>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const int64_t *>(index),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            num_index, vocab_size, dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia