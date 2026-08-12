#include "linear_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

template <typename T>
//低精度类型统一转换成float进行累加
float as_float(T value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<float>(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
//累加后的结果转换回低精度表示
T from_float(float value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<T>(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
void linear_rows(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t row_begin,
    size_t row_end,
    size_t out_features,
    size_t in_features) {
    for (size_t row = row_begin; row < row_end; ++row) {
        const T *input_row = in + row * in_features;
        T *output_row = out + row * out_features;

        for (size_t output_col = 0; output_col < out_features; ++output_col) {
            const T *weight_row = weight + output_col * in_features;
            float sum = bias == nullptr ? 0.0f : as_float(bias[output_col]);

            for (size_t input_col = 0; input_col < in_features; ++input_col) {
                sum += as_float(input_row[input_col]) * as_float(weight_row[input_col]);
            }

            output_row[output_col] = from_float<T>(sum);
        }
    }
}

template <typename T>
void linear_(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t rows,
    size_t out_features,
    size_t in_features) {
    if (rows == 0 || out_features == 0) {
        return;
    }

    const size_t work = rows * out_features * in_features;
    const unsigned int hardware_threads = std::max(1u, std::thread::hardware_concurrency());
    const size_t thread_count = work < (size_t(1) << 20)
        ? size_t(1)
        : std::min(rows, static_cast<size_t>(hardware_threads));

    if (thread_count == 1) {
        return linear_rows(
            out,
            in,
            weight,
            bias,
            0,
            rows,
            out_features,
            in_features);
    }

    std::vector<std::thread> workers;
    workers.reserve(thread_count);

    for (size_t thread_idx = 0; thread_idx < thread_count; ++thread_idx) {
        const size_t row_begin = rows * thread_idx / thread_count;
        const size_t row_end = rows * (thread_idx + 1) / thread_count;
        workers.emplace_back(
            linear_rows<T>,
            out,
            in,
            weight,
            bias,
            row_begin,
            row_end,
            out_features,
            in_features);
    }

    for (auto &worker : workers) {
        worker.join();
    }
}

} // namespace

namespace llaisys::ops::cpu {

void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t rows,
    size_t out_features,
    size_t in_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            rows,
            out_features,
            in_features);
    case LLAISYS_DTYPE_F16:
        return linear_(
            reinterpret_cast<fp16_t *>(out),
            reinterpret_cast<const fp16_t *>(in),
            reinterpret_cast<const fp16_t *>(weight),
            reinterpret_cast<const fp16_t *>(bias),
            rows,
            out_features,
            in_features);
    case LLAISYS_DTYPE_BF16:
        return linear_(
            reinterpret_cast<bf16_t *>(out),
            reinterpret_cast<const bf16_t *>(in),
            reinterpret_cast<const bf16_t *>(weight),
            reinterpret_cast<const bf16_t *>(bias),
            rows,
            out_features,
            in_features);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
