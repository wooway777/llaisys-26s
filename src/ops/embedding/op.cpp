#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    // TO_BE_IMPLEMENTED();
    CHECK_SAME_DEVICE(out, index, weight);
    CHECK_ARGUMENT(index->ndim() == 1, "embedding index must be 1D");
    CHECK_ARGUMENT(weight->ndim() == 2, "embedding weight must be 2D");
    CHECK_ARGUMENT(out->ndim() == 2, "embedding output must be 2D");
    CHECK_ARGUMENT(index->dtype() == LLAISYS_DTYPE_I64,
                    "embedding index must have I64 dtype");
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());

    CHECK_ARGUMENT(out->shape()[0] == index->shape()[0],
                    "embedding output sequence length mismatch");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[1],
                    "embedding output hidden size mismatch");
    ASSERT(out->isContiguous() && index->isContiguous() &&
            weight->isContiguous(),
        "Embedding: all tensors must be contiguous.");
    
    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    cpu::embedding(
        out->data(),
        index->data(),
        weight->data(),
        out->dtype(),
        index->shape()[0],
        weight->shape()[0],
        weight->shape()[1]
    );
}
} // namespace llaisys::ops
