#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/rope_cpu.hpp"
#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/rope_iluvatar.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rope_metax.hpp"
#endif

namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    CHECK_ARGUMENT(in->ndim() == 3, "RoPE input and output must be 3D");
    CHECK_ARGUMENT(in->shape()[2] % 2 == 0,
                   "RoPE head dimension must be even");
    CHECK_ARGUMENT(pos_ids->ndim() == 1
                       && pos_ids->shape()[0] == in->shape()[0]
                       && pos_ids->dtype() == LLAISYS_DTYPE_I64,
                   "RoPE position ids must be a matching 1D int64 tensor");
    CHECK_ARGUMENT(theta > 0.0f, "RoPE theta must be positive");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous()
                       && pos_ids->isContiguous(),
                   "RoPE tensors must be contiguous");

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rope(out->data(),
                         in->data(),
                         reinterpret_cast<const int64_t *>(pos_ids->data()),
                         out->dtype(),
                         in->shape()[0],
                         in->shape()[1],
                         in->shape()[2],
                         theta);
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::rope(
            out->data(), in->data(),
            reinterpret_cast<const int64_t *>(pos_ids->data()), out->dtype(),
            in->shape()[0], in->shape()[1], in->shape()[2], theta);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rope(
            out->data(), in->data(),
            reinterpret_cast<const int64_t *>(pos_ids->data()), out->dtype(),
            in->shape()[0], in->shape()[1], in->shape()[2], theta);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
