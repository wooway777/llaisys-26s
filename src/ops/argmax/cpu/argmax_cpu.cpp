#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

namespace llaisys::ops::cpu {

template <typename T>
void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t outer, size_t n) {
    for (size_t i = 0; i < outer; i++) {
        const T *row = vals + i * n;
        size_t idx = 0;
        float best = llaisys::utils::cast<float>(row[0]);
        for (size_t j = 1; j < n; j++) {
            float v = llaisys::utils::cast<float>(row[j]);
            if (v > best) {
                best = v;
                idx = j;
            }
        }
        max_idx[i] = static_cast<int64_t>(idx);
        max_val[i] = row[idx];
    }
}

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals,
            llaisysDataType_t vals_type, size_t outer, size_t n) {
    int64_t *idx_ptr = reinterpret_cast<int64_t *>(max_idx);
    switch (vals_type) {
    case LLAISYS_DTYPE_F32:
        return argmax_(idx_ptr, reinterpret_cast<float *>(max_val),
                       reinterpret_cast<const float *>(vals), outer, n);
    case LLAISYS_DTYPE_BF16:
        return argmax_(idx_ptr, reinterpret_cast<llaisys::bf16_t *>(max_val),
                       reinterpret_cast<const llaisys::bf16_t *>(vals), outer, n);
    case LLAISYS_DTYPE_F16:
        return argmax_(idx_ptr, reinterpret_cast<llaisys::fp16_t *>(max_val),
                       reinterpret_cast<const llaisys::fp16_t *>(vals), outer, n);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(vals_type);
    }
}

} // namespace llaisys::ops::cpu
