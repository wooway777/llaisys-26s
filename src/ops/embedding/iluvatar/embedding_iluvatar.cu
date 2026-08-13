#include "embedding_iluvatar.hpp"

#include "../../../device/iluvatar/iluvatar_check.hpp"
#include "../../../utils.hpp"
#include "../../iluvatar/iluvatar_common.cuh"

#include <cuda_runtime.h>

namespace llaisys::ops::iluvatar {

__device__ __forceinline__ int64_t read_index(const std::byte *index,
                                              llaisysDataType_t index_type, size_t i) {
    switch (index_type) {
    case LLAISYS_DTYPE_I32:
        return static_cast<int64_t>(reinterpret_cast<const int32_t *>(index)[i]);
    case LLAISYS_DTYPE_I64:
        return reinterpret_cast<const int64_t *>(index)[i];
    case LLAISYS_DTYPE_U32:
        return static_cast<int64_t>(reinterpret_cast<const uint32_t *>(index)[i]);
    case LLAISYS_DTYPE_U64:
        return static_cast<int64_t>(reinterpret_cast<const uint64_t *>(index)[i]);
    default:
        // Unreachable: the dispatcher validates the index type first.
        return 0;
    }
}

// One thread per (i, c) output element. `out[i, c] = weight[idx[i], c]` is a
// plain byte copy (no arithmetic), identical to the CPU memcpy.
template <typename T>
__global__ void embedding_kernel(T *out, const std::byte *index, const T *weight,
                                 llaisysDataType_t index_type, size_t num_indices,
                                 size_t num_embeddings, size_t embedding_dim) {
    size_t idx_ = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = num_indices * embedding_dim;
    if (idx_ >= total) {
        return;
    }
    size_t i = idx_ / embedding_dim;
    size_t c = idx_ % embedding_dim;
    int64_t row = read_index(index, index_type, i);
    // The CPU dispatcher validates bounds on the host; out-of-range indices are
    // a programming error. Silently skip on device (cannot throw from a kernel).
    if (row < 0 || row >= static_cast<int64_t>(num_embeddings)) {
        return;
    }
    out[idx_] = weight[static_cast<size_t>(row) * embedding_dim + c];
}

void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t index_type, llaisysDataType_t weight_type,
               size_t num_indices, size_t num_embeddings, size_t embedding_dim) {
    size_t total = num_indices * embedding_dim;
    if (total == 0) {
        return;
    }
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    switch (weight_type) {
    case LLAISYS_DTYPE_F32:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<float *>(out), index,
                                              reinterpret_cast<const float *>(weight),
                                              index_type, num_indices, num_embeddings,
                                              embedding_dim);
        break;
    case LLAISYS_DTYPE_BF16:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::bf16_t *>(out), index,
                                              reinterpret_cast<const llaisys::bf16_t *>(weight),
                                              index_type, num_indices, num_embeddings,
                                              embedding_dim);
        break;
    case LLAISYS_DTYPE_F16:
        embedding_kernel<<<blocks, threads>>>(reinterpret_cast<llaisys::fp16_t *>(out), index,
                                              reinterpret_cast<const llaisys::fp16_t *>(weight),
                                              index_type, num_indices, num_embeddings,
                                              embedding_dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(weight_type);
    }
    CHECK_ILUVATAR(cudaGetLastError());
    CHECK_ILUVATAR(cudaStreamSynchronize(0));
}

} // namespace llaisys::ops::iluvatar
