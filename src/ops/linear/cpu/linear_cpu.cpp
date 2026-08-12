#include "linear_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

template <typename T>
std::vector<float> convert_to_float(const T *source, size_t count) {
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i) {
        result[i] = llaisys::utils::cast<float>(source[i]);
    }
    return result;
}

template <typename T>
void linear_(T *out,
             const T *in,
             const T *weight,
             const T *bias,
             size_t rows,
             size_t output_features,
             size_t input_features) {
    if (rows == 0 || output_features == 0) {
        return;
    }

    std::vector<float> input_buffer;
    std::vector<float> weight_buffer;
    std::vector<float> bias_buffer;
    const float *input_float;
    const float *weight_float;
    const float *bias_float = nullptr;

    if constexpr (std::is_same_v<T, float>) {
        input_float = in;
        weight_float = weight;
        bias_float = bias;
    } else {
        input_buffer = convert_to_float(in, rows * input_features);
        weight_buffer =
            convert_to_float(weight, output_features * input_features);
        input_float = input_buffer.data();
        weight_float = weight_buffer.data();
        if (bias != nullptr) {
            bias_buffer = convert_to_float(bias, output_features);
            bias_float = bias_buffer.data();
        }
    }

    const size_t output_count = rows * output_features;
    const size_t thread_count = std::min(
        output_count,
        static_cast<size_t>(std::max(1u, std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    workers.reserve(thread_count);

    for (size_t thread = 0; thread < thread_count; ++thread) {
        const size_t output_begin = output_count * thread / thread_count;
        const size_t output_end = output_count * (thread + 1) / thread_count;
        workers.emplace_back([=]() {
            for (size_t output_index = output_begin;
                 output_index < output_end;
                 ++output_index) {
                const size_t row = output_index / output_features;
                const size_t output = output_index % output_features;
                const float *input_row = input_float + row * input_features;
                const float *weight_row =
                    weight_float + output * input_features;
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                float sum2 = 0.0f;
                float sum3 = 0.0f;
                size_t input = 0;
                for (; input + 4 <= input_features; input += 4) {
                    sum0 += input_row[input] * weight_row[input];
                    sum1 += input_row[input + 1] * weight_row[input + 1];
                    sum2 += input_row[input + 2] * weight_row[input + 2];
                    sum3 += input_row[input + 3] * weight_row[input + 3];
                }
                float sum = sum0 + sum1 + sum2 + sum3;
                for (; input < input_features; ++input) {
                    sum += input_row[input] * weight_row[input];
                }
                if (bias_float != nullptr) {
                    sum += bias_float[output];
                }
                out[output_index] = llaisys::utils::cast<T>(sum);
            }
        });
    }

    for (auto &worker : workers) {
        worker.join();
    }
}

} // namespace

namespace llaisys::ops::cpu {
void linear(std::byte *out,
            const std::byte *in,
            const std::byte *weight,
            const std::byte *bias,
            llaisysDataType_t dtype,
            size_t rows,
            size_t output_features,
            size_t input_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out),
                       reinterpret_cast<const float *>(in),
                       reinterpret_cast<const float *>(weight),
                       reinterpret_cast<const float *>(bias),
                       rows, output_features, input_features);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<fp16_t *>(out),
                       reinterpret_cast<const fp16_t *>(in),
                       reinterpret_cast<const fp16_t *>(weight),
                       reinterpret_cast<const fp16_t *>(bias),
                       rows, output_features, input_features);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<bf16_t *>(out),
                       reinterpret_cast<const bf16_t *>(in),
                       reinterpret_cast<const bf16_t *>(weight),
                       reinterpret_cast<const bf16_t *>(bias),
                       rows, output_features, input_features);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
