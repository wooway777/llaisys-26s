#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/rms_norm_cpu.hpp"
#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/rms_norm_iluvatar.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rms_norm_metax.hpp"
#endif

namespace llaisys::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    CHECK_ARGUMENT(in->ndim() == 2, "RMSNorm input and output must be 2D");
    CHECK_ARGUMENT(weight->ndim() == 1
                       && weight->shape()[0] == in->shape()[1],
                   "RMSNorm weight shape is invalid");
    CHECK_ARGUMENT(eps >= 0.0f, "RMSNorm epsilon must be non-negative");
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous()
                       && weight->isContiguous(),
                   "RMSNorm tensors must be contiguous");

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rms_norm(out->data(), in->data(), weight->data(),
                             out->dtype(), in->shape()[0], in->shape()[1], eps);
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::rmsNorm(
            out->data(), in->data(), weight->data(), out->dtype(),
            in->shape()[0], in->shape()[1], eps);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::rmsNorm(
            out->data(), in->data(), weight->data(), out->dtype(),
            in->shape()[0], in->shape()[1], eps);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
