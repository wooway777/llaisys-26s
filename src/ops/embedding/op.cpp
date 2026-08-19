#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

#ifdef ENABLE_NVIDIA_API
#include "nvidia/embedding_nvidia.hpp"
#endif

#ifdef ENABLE_MUSA_API
#include "musa/embedding_musa.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/embedding_metax.hpp"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);

    // Check dimension and shape
    ASSERT(index->ndim() == 1, "Embedding: index must be a 1-D tensor.");
    ASSERT(weight->ndim() == 2, "Embedding: weight must be a 2-D tensor.");
    ASSERT(out->ndim() == 2, "Embedding: out must be a 2-D tensor.");

    size_t n = index->shape()[0];
    size_t d = weight->shape()[1];

    ASSERT(out->shape()[0] == n, "Embedding: out.shape[0] must equal index.shape[0].");
    ASSERT(out->shape()[1] == d, "Embedding: out.shape[1] must equal weight.shape[1].");

    ASSERT(index->dtype() == LLAISYS_DTYPE_I64, "Embedding: index must be of type Int64.");
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());

    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
           "Embedding: all tensors must be contiguous.");

    // always support cpu calculation
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(out->data(), index->data(), weight->data(), out->dtype(), n, d);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::embedding(out->data(), index->data(), weight->data(), out->dtype(), n, d);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        return nvidia::embedding(out->data(), index->data(), weight->data(), out->dtype(), n, d);
#endif
#ifdef ENABLE_MUSA_API
    case LLAISYS_DEVICE_MUSA:
        return musa::embedding(out->data(), index->data(), weight->data(), out->dtype(), n, d);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::embedding(out->data(), index->data(), weight->data(), out->dtype(), n, d);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
