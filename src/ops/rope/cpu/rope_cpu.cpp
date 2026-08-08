#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <functional>

template <typename T>
void rope_(T *out, const T *in, const int64_t *pos_ids, const float theta, size_t seq_len, size_t n_head, size_t d) {
    size_t half_d = d / 2;
    std::function<size_t(size_t, size_t, size_t)> index = [n_head, d](size_t i, size_t j, size_t k) {
        return i * n_head * d + j * d + k;
    };
    std::function<float(T)> cast = llaisys::utils::cast<float, T>;
    std::function<T(float)> rev = llaisys::utils::cast<T, float>;
    for (size_t i = 0; i < seq_len; i++) {
        for (size_t j = 0; j < n_head; j++) {
            for (size_t k = 0; k < half_d; k++) {
                float phi = llaisys::utils::cast<float>(pos_ids[i]) / std::pow(theta, 2 * k / static_cast<float>(d));
                out[index(i, j, k)] = rev(cast(in[index(i, j, k)]) * std::cos(phi) - cast(in[index(i, j, k + half_d)]) * std::sin(phi));
                out[index(i, j, k + half_d)] = rev(cast(in[index(i, j, k + half_d)]) * std::cos(phi) + cast(in[index(i, j, k)]) * std::sin(phi));
            }
        }
    }
}

namespace llaisys::ops::cpu {
void rope(std::byte *out, std::byte *in, std::byte *pos_ids, float theta, llaisysDataType_t type, size_t seq_len, size_t n_head, size_t d) {
    switch (type) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in), reinterpret_cast<const int64_t *>(pos_ids), theta, seq_len, n_head, d);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out), reinterpret_cast<const llaisys::bf16_t *>(in), reinterpret_cast<const int64_t *>(pos_ids), theta, seq_len, n_head, d);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out), reinterpret_cast<const llaisys::fp16_t *>(in), reinterpret_cast<const int64_t *>(pos_ids), theta, seq_len, n_head, d);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::cpu
