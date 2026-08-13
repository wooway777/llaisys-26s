#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.hpp"
#endif

#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/embedding_iluvatar.hpp"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);

    // Validate index is integer type
    CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I32 ||
                       index->dtype() == LLAISYS_DTYPE_I64 ||
                       index->dtype() == LLAISYS_DTYPE_U32 ||
                       index->dtype() == LLAISYS_DTYPE_U64,
                   "Embedding: index tensor must be integer type (i32, i64, u32, u64).");

    // Validate out and weight have same floating-point dtype
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());

    // Validate weight is 2D: (num_embeddings, embedding_dim)
    CHECK_ARGUMENT(weight->ndim() == 2,
                   "Embedding: weight tensor must be 2D (num_embeddings, embedding_dim).");

    // Validate output shape: (*index_shape, embedding_dim)
    CHECK_ARGUMENT(out->ndim() == index->ndim() + 1,
                   "Embedding: output ndim must be index ndim + 1.");
    for (size_t i = 0; i < index->ndim(); i++) {
        CHECK_ARGUMENT(out->shape()[i] == index->shape()[i],
                       "Embedding: output leading dimensions must match index shape.");
    }
    CHECK_ARGUMENT(out->shape().back() == weight->shape()[1],
                   "Embedding: output last dimension must match embedding_dim.");

    // Require contiguous tensors for correct memcpy
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
           "Embedding: all tensors must be contiguous.");

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        size_t num_indices = index->numel();
        size_t num_embeddings = weight->shape()[0];
        size_t embedding_dim = weight->shape()[1];
        return cpu::embedding(out->data(), index->data(), weight->data(),
                              index->dtype(), weight->dtype(),
                              num_indices, num_embeddings, embedding_dim);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU: {
        size_t num_indices = index->numel();
        size_t num_embeddings = weight->shape()[0];
        size_t embedding_dim = weight->shape()[1];
        return cpu::embedding(out->data(), index->data(), weight->data(),
                              index->dtype(), weight->dtype(),
                              num_indices, num_embeddings, embedding_dim);
    }
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA: {
        size_t num_indices = index->numel();
        size_t num_embeddings = weight->shape()[0];
        size_t embedding_dim = weight->shape()[1];
        return nvidia::embedding(out->data(), index->data(), weight->data(),
                                 index->dtype(), weight->dtype(),
                                 num_indices, num_embeddings, embedding_dim);
    }
#endif
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR: {
        size_t num_indices = index->numel();
        size_t num_embeddings = weight->shape()[0];
        size_t embedding_dim = weight->shape()[1];
        return iluvatar::embedding(out->data(), index->data(), weight->data(),
                                   index->dtype(), weight->dtype(),
                                   num_indices, num_embeddings, embedding_dim);
    }
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
