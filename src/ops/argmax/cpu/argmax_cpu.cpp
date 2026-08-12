#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename VT, typename IT>
void argmax_(IT *max_idx, VT *max_val, const VT *vals, size_t size) {
    max_val[0] = vals[0];
    max_idx[0] = 0;
    for (size_t i=1; i<size; i++){
        if constexpr (std::is_same_v<VT, llaisys::bf16_t> || std::is_same_v<VT, llaisys::fp16_t>) {
            if (llaisys::utils::cast<float>(vals[i]) > llaisys::utils::cast<float>(max_val[0])) {
                max_val[0] = vals[i];
                max_idx[0]  = i;
            }
        } else {
            if (vals[i] > max_val[0]) {
                max_val[0] = vals[i];
                max_idx[0] = i;
            }
        }
    }
}

namespace llaisys::ops::cpu {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t val_type, llaisysDataType_t idx_type, size_t size) {
    switch (val_type) {
    case LLAISYS_DTYPE_F32:
        if (idx_type == LLAISYS_DTYPE_U32)
            argmax_<float, uint32_t>(reinterpret_cast<uint32_t *>(max_idx), reinterpret_cast<float *>(max_val), reinterpret_cast<const float *>(vals), size);
        else
            argmax_<float, uint64_t>(reinterpret_cast<uint64_t *>(max_idx), reinterpret_cast<float *>(max_val), reinterpret_cast<const float *>(vals), size);
        break;
    case LLAISYS_DTYPE_BF16:
        if (idx_type == LLAISYS_DTYPE_U32)
            argmax_<llaisys::bf16_t, uint32_t>(reinterpret_cast<uint32_t *>(max_idx), reinterpret_cast<llaisys::bf16_t *>(max_val),
                                               reinterpret_cast<const llaisys::bf16_t *>(vals), size);
        else
            argmax_<llaisys::bf16_t, uint64_t>(reinterpret_cast<uint64_t *>(max_idx), reinterpret_cast<llaisys::bf16_t *>(max_val),
                                               reinterpret_cast<const llaisys::bf16_t *>(vals), size);
        break;
    case LLAISYS_DTYPE_F16:
        if (idx_type == LLAISYS_DTYPE_U32)
            argmax_<llaisys::fp16_t, uint32_t>(reinterpret_cast<uint32_t *>(max_idx), reinterpret_cast<llaisys::fp16_t *>(max_val),
                                               reinterpret_cast<const llaisys::fp16_t *>(vals), size);
        else
            argmax_<llaisys::fp16_t, uint64_t>(reinterpret_cast<uint64_t *>(max_idx), reinterpret_cast<llaisys::fp16_t *>(max_val),
                                               reinterpret_cast<const llaisys::fp16_t *>(vals), size);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(val_type);
    }
}
}

