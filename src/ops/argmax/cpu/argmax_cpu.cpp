#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T, typename IdxT>
void argmax_(IdxT *max_idx, T *max_val, const T *vals, size_t numel) {
    T best_val = vals[0];
    IdxT best_idx = 0;
    for (size_t i = 1; i < numel; i++) {
        float val_f = llaisys::utils::cast<float>(vals[i]);
        float best_f = llaisys::utils::cast<float>(best_val);
        if (val_f > best_f) {
            best_val = vals[i];
            best_idx = static_cast<IdxT>(i);
        }
    }
    max_idx[0] = best_idx;
    max_val[0] = best_val;
}

namespace llaisys::ops::cpu {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t idx_type, llaisysDataType_t val_type, size_t numel) {
    // idx_type is always I64
    auto *idx_ptr = reinterpret_cast<int64_t *>(max_idx);

    switch (val_type) {
    case LLAISYS_DTYPE_F32:
        return argmax_(idx_ptr, reinterpret_cast<float *>(max_val),
                       reinterpret_cast<const float *>(vals), numel);
    case LLAISYS_DTYPE_F16:
        return argmax_(idx_ptr, reinterpret_cast<fp16_t *>(max_val),
                       reinterpret_cast<const fp16_t *>(vals), numel);
    case LLAISYS_DTYPE_BF16:
        return argmax_(idx_ptr, reinterpret_cast<bf16_t *>(max_val),
                       reinterpret_cast<const bf16_t *>(vals), numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(val_type);
    }
}
} // namespace llaisys::ops::cpu
