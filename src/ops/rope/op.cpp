#include "op.hpp"
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/rope_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.hpp"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_ARGUMENT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "Rope: pos_ids must be of type int64.");
    CHECK_ARGUMENT(in->ndim() == 3, "Rope: in must be a 3D tensor.");
    CHECK_ARGUMENT(pos_ids->ndim() == 1, "Rope: pos_ids must be a 1D tensor.");
    CHECK_ARGUMENT(out->ndim() == 3, "Rope: out must be a 3D tensor.");
    CHECK_ARGUMENT(out->shape()[0] == in->shape()[0] && out->shape()[1] == in->shape()[1] && out->shape()[2] == in->shape()[2], "Rope: out and in must have the same shape.");
    size_t sqe_len = in->shape()[0];
    size_t n_heads = in->shape()[1];
    size_t head_dim = in->shape()[2];
    CHECK_ARGUMENT(pos_ids->shape()[0] == sqe_len, "Rope: pos_ids length must match in's first dimension.");
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(), "Rope: all tensors must be contiguous.");
    CHECK_ARGUMENT(head_dim % 2 == 0, "Rope: head_dim must be even.");
    CHECK_ARGUMENT(theta > 0, "Rope: theta must be greater than 0.");
    if(in->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), sqe_len, n_heads, head_dim, theta);
    }
    llaisys::core::context().setDevice(in->deviceType(), in->deviceId());
    switch (in->deviceType()) {
        case LLAISYS_DEVICE_CPU:
            return cpu::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), sqe_len, n_heads, head_dim, theta);
#ifdef ENABLE_NVIDIA_API
        case LLAISYS_DEVICE_NVIDIA:
            return nvidia::rope(out->data(), in->data(), pos_ids->data(), out->dtype(), sqe_len, n_heads, head_dim, theta);
#endif
        default:
            EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops

