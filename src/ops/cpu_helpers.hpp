#pragma once

#include "../utils.hpp"

#include <cstddef>
#include <cstdint>

namespace llaisys::ops {

template <typename T>
inline float to_float(T value) {
    return utils::cast<float>(value);
}

template <typename T>
inline T from_float(float value) {
    return utils::cast<T>(value);
}

inline float read_float(const std::byte *data, llaisysDataType_t dtype, size_t index) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return reinterpret_cast<const float *>(data)[index];
    case LLAISYS_DTYPE_F16:
        return utils::cast<float>(reinterpret_cast<const fp16_t *>(data)[index]);
    case LLAISYS_DTYPE_BF16:
        return utils::cast<float>(reinterpret_cast<const bf16_t *>(data)[index]);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
        return 0.0f;
    }
}

inline void write_float(std::byte *data, llaisysDataType_t dtype, size_t index, float value) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        reinterpret_cast<float *>(data)[index] = value;
        return;
    case LLAISYS_DTYPE_F16:
        reinterpret_cast<fp16_t *>(data)[index] = utils::cast<fp16_t>(value);
        return;
    case LLAISYS_DTYPE_BF16:
        reinterpret_cast<bf16_t *>(data)[index] = utils::cast<bf16_t>(value);
        return;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

inline int64_t read_i64(const std::byte *data, size_t index) {
    return reinterpret_cast<const int64_t *>(data)[index];
}

inline void write_i64(std::byte *data, size_t index, int64_t value) {
    reinterpret_cast<int64_t *>(data)[index] = value;
}

} // namespace llaisys::ops
