#include "op.hpp"

#include "../../utils.hpp"
#include "cpu/argmax_cpu.hpp"
#ifdef ENABLE_ILUVATAR_API
#include "iluvatar/argmax_iluvatar.hpp"
#endif

#ifdef ENABLE_METAX_API
#include "metax/argmax_metax.hpp"
#endif

namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    CHECK_ARGUMENT(vals->ndim() == 1 && vals->numel() > 0,
                   "Argmax input must be a non-empty 1D tensor");
    CHECK_ARGUMENT(max_idx->ndim() == 1 && max_idx->numel() == 1,
                   "Argmax index output must contain one element");
    CHECK_ARGUMENT(max_val->ndim() == 1 && max_val->numel() == 1,
                   "Argmax value output must contain one element");
    CHECK_ARGUMENT(max_idx->dtype() == LLAISYS_DTYPE_I64,
                   "Argmax index output must use int64");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());
    CHECK_ARGUMENT(max_idx->isContiguous() && max_val->isContiguous()
                       && vals->isContiguous(),
                   "Argmax tensors must be contiguous");

    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::argmax(max_idx->data(), max_val->data(), vals->data(),
                           vals->dtype(), vals->numel());
#ifdef ENABLE_ILUVATAR_API
    case LLAISYS_DEVICE_ILUVATAR:
        return iluvatar::argmax(max_idx->data(), max_val->data(), vals->data(),
                                vals->dtype(), vals->numel());
#endif
#ifdef ENABLE_METAX_API
    case LLAISYS_DEVICE_METAX:
        return metax::argmax(max_idx->data(), max_val->data(), vals->data(),
                             vals->dtype(), vals->numel());
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace llaisys::ops
