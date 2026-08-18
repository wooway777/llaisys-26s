#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/linear_cpu.hpp"
#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/linear_iluvatar.hpp"
#endif
#ifdef ENABLE_METAX_API
#include "metax/linear_metax.hpp"
#endif

namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    if (bias) {
        CHECK_SAME_DEVICE(out, bias);
    }
    CHECK_ARGUMENT(out->ndim() == 2 && in->ndim() == 2
                       && weight->ndim() == 2,
                   "Linear output, input, and weight must be 2D");
    CHECK_ARGUMENT(out->shape()[0] == in->shape()[0],
                   "Linear output and input row counts must match");
    CHECK_ARGUMENT(out->shape()[1] == weight->shape()[0]
                       && in->shape()[1] == weight->shape()[1],
                   "Linear matrix dimensions are incompatible");
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    if (bias) {
        CHECK_ARGUMENT(bias->ndim() == 1
                           && bias->shape()[0] == out->shape()[1],
                       "Linear bias shape is invalid");
        CHECK_SAME_DTYPE(out->dtype(), bias->dtype());
    }
    CHECK_ARGUMENT(out->isContiguous() && in->isContiguous()
                       && weight->isContiguous()
                       && (!bias || bias->isContiguous()),
                   "Linear tensors must be contiguous");

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(),
                           in->data(),
                           weight->data(),
                           bias ? bias->data() : nullptr,
                           out->dtype(),
                           in->shape()[0],
                           weight->shape()[0],
                           in->shape()[1]);
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::linear(out->data(), in->data(), weight->data(),
                                bias ? bias->data() : nullptr, out->dtype(),
                                in->shape()[0], weight->shape()[0],
                                in->shape()[1]);
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::linear(out->data(), in->data(), weight->data(),
                                bias ? bias->data() : nullptr, out->dtype(),
                                in->shape()[0], weight->shape()[0],
                                in->shape()[1]);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
