#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/argmax_cpu.hpp"

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    // TO_BE_IMPLEMENTED();
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_ARGUMENT(vals->ndim() == 1, "argmax input must be 1D");
    CHECK_ARGUMENT(max_idx->ndim() == 1 && max_idx->shape()[0] == 1,
                    "argmax index output must have shape [1]");
    CHECK_ARGUMENT(max_val->ndim() == 1 && max_val->shape()[0] == 1,
                    "argmax value output must have shape [1]");
    CHECK_ARGUMENT(max_idx->dtype() == LLAISYS_DTYPE_I64,
                    "argmax index output must have I64 dtype");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());
    ASSERT(max_idx->isContiguous() && max_val->isContiguous() &&
                vals->isContiguous(),
            "Argmax: all tensors must be contiguous.");

    if (vals->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    cpu::argmax(
        max_idx->data(),
        max_val->data(),
        vals->data(),
        vals->dtype(),
        vals->numel()
    );
}
} // namespace llaisys::ops
