#include "embedding_iluvatar.cuh"

#include "../../../utils.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

template <typename T>
__global__ void embeddingKernel(
    T *out,
    const int64_t *indices,
    const T *weight,
    size_t num_indices,
    size_t num_embeddings,
    size_t embedding_dim) {

    const size_t output_index =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    const size_t output_numel =
        num_indices * embedding_dim;

    if (output_index >= output_numel) {
        return;
    }

    const size_t index_position =
        output_index / embedding_dim;

    const size_t column =
        output_index % embedding_dim;

    const int64_t row = indices[index_position];

    // 防止索引越过 embedding 权重范围。
    if (row < 0
        || static_cast<size_t>(row) >= num_embeddings) {
        return;
    }

    out[output_index] =
        weight[
            static_cast<size_t>(row) * embedding_dim
            + column];
}

template <typename T>
void launchEmbedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    size_t num_indices,
    size_t num_embeddings,
    size_t embedding_dim) {

    const size_t output_numel =
        num_indices * embedding_dim;

    if (output_numel == 0) {
        return;
    }

    constexpr unsigned int block_size = 256;

    const unsigned int grid_size =
        static_cast<unsigned int>(
            (output_numel + block_size - 1)
            / block_size);

    embeddingKernel<T><<<grid_size, block_size>>>(
        reinterpret_cast<T *>(out),
        reinterpret_cast<const int64_t *>(index),
        reinterpret_cast<const T *>(weight),
        num_indices,
        num_embeddings,
        embedding_dim);

    const cudaError_t status = cudaGetLastError();
    ASSERT(status == cudaSuccess, cudaGetErrorString(status));
}

} // namespace

namespace llaisys::ops::iluvatar {

void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    size_t num_indices,
    size_t num_embeddings,
    size_t embedding_dim,
    size_t element_size) {

    switch (element_size) {
    case sizeof(uint16_t):
        return launchEmbedding<uint16_t>(
            out,
            index,
            weight,
            num_indices,
            num_embeddings,
            embedding_dim);

    case sizeof(uint32_t):
        return launchEmbedding<uint32_t>(
            out,
            index,
            weight,
            num_indices,
            num_embeddings,
            embedding_dim);

    default:
        throw std::invalid_argument(
            "Embedding: unsupported element size.");
    }
}

} // namespace llaisys::ops::iluvatar
