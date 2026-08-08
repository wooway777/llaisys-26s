#include "swiglu_cpu.hpp"

#include "../../../utils.hpp"

#include <functional>
#include <cmath>

template <typename T>
void swiglu_(T *out, const T *gate, const T *up, size_t seq_len, size_t intermediate_size) {
    std::function<size_t(size_t, size_t)> index = [intermediate_size](size_t i, size_t j) {
        return i * intermediate_size + j;
    };
    std::function<float(T)> cast = [](T x) {
        return llaisys::utils::cast<float, T>(x);
    };
    std::function<T(float)> rev = [](float x) {
        return llaisys::utils::cast<T, float>(x);
    };
    for (size_t i = 0; i < seq_len; i++) {
        for (size_t j = 0; j < intermediate_size; j++) {
            out[index(i, j)] = rev(cast(up[index(i, j)]) * cast(gate[index(i, j)]) / (1 + std::exp(-cast(gate[index(i, j)]))));
        }
    }
}

namespace llaisys::ops::cpu {
void swiglu(std::byte *out, std::byte *gate, std::byte *up, llaisysDataType_t type, size_t seq_len, size_t intermediate_size) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return swiglu_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(gate), reinterpret_cast<const float *>(up), seq_len, intermediate_size);
    case LLAISYS_DTYPE_BF16:
        return swiglu_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(gate), reinterpret_cast<const llaisys::bf16_t *>(up), seq_len, intermediate_size);
    case LLAISYS_DTYPE_F16:
        return swiglu_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(gate), reinterpret_cast<const llaisys::fp16_t *>(up), seq_len, intermediate_size);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
