#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/embedding_cpu.hpp"
#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/embedding_iluvatar.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/embedding_metax.hpp"
#endif

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_ARGUMENT(index->ndim() == 1 && index->dtype() == LLAISYS_DTYPE_I64,
                   "Embedding indices must be a 1D int64 tensor");
    CHECK_ARGUMENT(weight->ndim() == 2, "Embedding weight must be a 2D tensor");
    CHECK_ARGUMENT(out->ndim() == 2, "Embedding output must be a 2D tensor");
    CHECK_ARGUMENT(out->shape()[0] == index->shape()[0]
                       && out->shape()[1] == weight->shape()[1],
                   "Embedding output shape is invalid");
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());
    CHECK_ARGUMENT(out->isContiguous() && index->isContiguous()
                       && weight->isContiguous(),
                   "Embedding tensors must be contiguous");

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::embedding(out->data(),
                              reinterpret_cast<const int64_t *>(index->data()),
                              weight->data(),
                              index->numel(),
                              weight->shape()[0],
                              weight->shape()[1] * weight->elementSize());
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::embedding(
            out->data(), reinterpret_cast<const int64_t *>(index->data()),
            weight->data(), index->numel(), weight->shape()[0],
            weight->shape()[1] * weight->elementSize());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::embedding(
            out->data(), reinterpret_cast<const int64_t *>(index->data()),
            weight->data(), index->numel(), weight->shape()[0],
            weight->shape()[1] * weight->elementSize());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
