#include "argmax_cpu.hpp"
#include "../../../utils.hpp"

#include <cstdint>
#include <limits>

template <typename T>
void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t numel) {
    int64_t max_i = 0;
    float max_v = llaisys::utils::cast<float>(vals[0]);

#pragma omp parallel
    {
        int64_t local_i = -1;
        float local_v = -std::numeric_limits<float>::infinity();
#pragma omp for nowait
        for (int64_t i = 1; i < static_cast<int64_t>(numel); ++i) {
            const float current = llaisys::utils::cast<float>(vals[i]);
            if (current > local_v) {
                local_v = current;
                local_i = i;
            }
        }
#pragma omp critical
        {
            if (local_i >= 0 && local_v > max_v) {
                max_v = local_v;
                max_i = local_i;
            }
        }
    }

    max_idx[0] = static_cast<int64_t>(max_i);
    max_val[0] = vals[max_i];
}

namespace llaisys::ops::cpu {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t numel) {
    auto *index = reinterpret_cast<int64_t *>(max_idx);

    switch (type) {
    case LLAISYS_DTYPE_F32:
        return argmax_(
            index,
            reinterpret_cast<float *>(max_val),
            reinterpret_cast<const float *>(vals),
            numel
        );

    case LLAISYS_DTYPE_BF16:
        return argmax_(
            index,
            reinterpret_cast<llaisys::bf16_t *>(max_val),
            reinterpret_cast<const llaisys::bf16_t *>(vals),
            numel
        );

    case LLAISYS_DTYPE_F16:
        return argmax_(
            index,
            reinterpret_cast<llaisys::fp16_t *>(max_val),
            reinterpret_cast<const llaisys::fp16_t *>(vals),
            numel
        );

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}

} // namespace llaisys::ops::cpu
