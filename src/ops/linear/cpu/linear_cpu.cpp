#include "linear_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <vector>

namespace llaisys::ops::cpu {
template <typename T>
static void linear_(T *out, const T *in, const T *weight, const T *bias,
                    size_t rows, size_t in_features, size_t out_features) {
    // Transpose W once so that the hot loop reads a contiguous [out_features]
    // row. A small row tile then reuses that row for several input rows.
    std::vector<float> transposed_weight(in_features * out_features);
    for (size_t col = 0; col < out_features; ++col) {
        for (size_t k = 0; k < in_features; ++k) {
            transposed_weight[k * out_features + col] = utils::cast<float>(weight[col * in_features + k]);
        }
    }

    std::vector<float> accumulator(rows * out_features);
    for (size_t row = 0; row < rows; ++row) {
        float *y = accumulator.data() + row * out_features;
        if (bias == nullptr) {
            std::fill(y, y + out_features, 0.0f);
        } else {
            for (size_t col = 0; col < out_features; ++col) {
                y[col] = utils::cast<float>(bias[col]);
            }
        }
    }

    constexpr size_t ROW_TILE = 16;
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (ptrdiff_t row_begin = 0; row_begin < static_cast<ptrdiff_t>(rows); row_begin += ROW_TILE) {
        const size_t first_row = static_cast<size_t>(row_begin);
        const size_t row_end = std::min(first_row + ROW_TILE, rows);
        for (size_t k = 0; k < in_features; ++k) {
            const float *w = transposed_weight.data() + k * out_features;
            for (size_t row = first_row; row < row_end; ++row) {
                const float x = utils::cast<float>(in[row * in_features + k]);
                float *y = accumulator.data() + row * out_features;
                for (size_t col = 0; col < out_features; ++col) {
                    y[col] += x * w[col];
                }
            }
        }
    }

    for (size_t i = 0; i < rows * out_features; ++i) {
        out[i] = utils::cast<T>(accumulator[i]);
    }
}

template <>
void linear_<float>(float *out, const float *in, const float *weight, const float *bias,
                    size_t rows, size_t in_features, size_t out_features) {
    std::vector<float> transposed_weight(in_features * out_features);
    for (size_t col = 0; col < out_features; ++col) {
        for (size_t k = 0; k < in_features; ++k) {
            transposed_weight[k * out_features + col] = weight[col * in_features + k];
        }
    }

    for (size_t row = 0; row < rows; ++row) {
        float *y = out + row * out_features;
        if (bias == nullptr) {
            std::fill(y, y + out_features, 0.0f);
        } else {
            std::copy(bias, bias + out_features, y);
        }
    }

    constexpr size_t ROW_TILE = 16;
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (ptrdiff_t row_begin = 0; row_begin < static_cast<ptrdiff_t>(rows); row_begin += ROW_TILE) {
        const size_t first_row = static_cast<size_t>(row_begin);
        const size_t row_end = std::min(first_row + ROW_TILE, rows);
        for (size_t k = 0; k < in_features; ++k) {
            const float *w = transposed_weight.data() + k * out_features;
            for (size_t row = first_row; row < row_end; ++row) {
                const float x = in[row * in_features + k];
                float *y = out + row * out_features;
                for (size_t col = 0; col < out_features; ++col) {
                    y[col] += x * w[col];
                }
            }
        }
    }
}

void linear(std::byte *out, const std::byte *in, const std::byte *weight, const std::byte *bias,
            llaisysDataType_t dtype, size_t rows, size_t in_features, size_t out_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
                       reinterpret_cast<const float *>(weight), reinterpret_cast<const float *>(bias),
                       rows, in_features, out_features);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<fp16_t *>(out), reinterpret_cast<const fp16_t *>(in),
                       reinterpret_cast<const fp16_t *>(weight), reinterpret_cast<const fp16_t *>(bias),
                       rows, in_features, out_features);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<bf16_t *>(out), reinterpret_cast<const bf16_t *>(in),
                       reinterpret_cast<const bf16_t *>(weight), reinterpret_cast<const bf16_t *>(bias),
                       rows, in_features, out_features);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
