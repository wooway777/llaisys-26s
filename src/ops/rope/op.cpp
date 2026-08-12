#include "op.hpp"

#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

namespace llaisys::ops {

void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_ARGUMENT(in->ndim() == 3 && out->ndim() == 3,
                    "RoPE input and output must be 3D");
    CHECK_ARGUMENT(pos_ids->ndim() == 1,
                    "RoPE position ids must be 1D");
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64,
                    "RoPE position ids must have I64 dtype");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());

    CHECK_ARGUMENT(out->shape() == in->shape(),
                    "RoPE output shape must match input");
    CHECK_ARGUMENT(pos_ids->shape()[0] == in->shape()[0],
                    "RoPE position count must equal sequence length");
    CHECK_ARGUMENT(in->shape()[2] % 2 == 0,
                    "RoPE head dimension must be even");
    CHECK_ARGUMENT(theta > 0.0f, "RoPE theta must be positive");

    ASSERT(out->isContiguous() && in->isContiguous() &&
                pos_ids->isContiguous(),
            "RoPE: all tensors must be contiguous.");

    if (out->deviceType() != LLAISYS_DEVICE_CPU) {
        EXCEPTION_UNSUPPORTED_DEVICE;
    }

    cpu::rope(
        out->data(),
        in->data(),
        pos_ids->data(),
        out->dtype(),
        in->shape()[0],
        in->shape()[1],
        in->shape()[2],
        theta);
}

} // namespace llaisys::ops
