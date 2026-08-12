#include "rope_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>
#include <type_traits>
#include <vector>

namespace {

template <typename T>
float as_float(T value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<float>(value);
    } 
    else {
        return static_cast<float>(value);
    }
}

template <typename T>
T from_float(float value) {
    if constexpr (std::is_same_v<T, llaisys::fp16_t> || std::is_same_v<T, llaisys::bf16_t>) {
        return llaisys::utils::cast<T>(value);
    } 
    else {
        return static_cast<T>(value);
    }
}

template <typename T>
void rope_(
    T *out,
    const T *in,
    const int64_t *pos_ids,
    size_t sequence_length,
    size_t head_count,
    size_t head_dimension,
    float theta) {
    const size_t half_dimension = head_dimension / 2;

    std::vector<double> inverse_frequency(half_dimension);
    for (size_t feature = 0; feature < half_dimension; ++feature) {
        const double exponent = 2.0 * static_cast<double>(feature) / static_cast<double>(head_dimension);
        inverse_frequency[feature] = 1.0 / std::pow(static_cast<double>(theta), exponent);
    }

    for (size_t token = 0; token < sequence_length; ++token) {
        const double position = static_cast<double>(pos_ids[token]);

        for (size_t head = 0; head < head_count; ++head) {
            const size_t vector_offset = (token * head_count + head) * head_dimension;
            const T *input_vector = in + vector_offset;
            T *output_vector = out + vector_offset;

            for (size_t feature = 0; feature < half_dimension; ++feature) {
                const float angle = static_cast<float>(position * inverse_frequency[feature]);
                const float sine = std::sin(angle);
                const float cosine = std::cos(angle);
                const float a = as_float(input_vector[feature]);
                const float b = as_float(input_vector[feature + half_dimension]);

                output_vector[feature] = from_float<T>(a * cosine - b * sine);
                output_vector[feature + half_dimension] = from_float<T>(b * cosine + a * sine);
            }
        }
    }
}

} // namespace

namespace llaisys::ops::cpu {

void rope(
    std::byte *out,
    const std::byte *in,
    const int64_t *pos_ids,
    llaisysDataType_t dtype,
    size_t sequence_length,
    size_t head_count,
    size_t head_dimension,
    float theta) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            pos_ids,
            sequence_length,
            head_count,
            head_dimension,
            theta);
    case LLAISYS_DTYPE_F16:
        return rope_(
            reinterpret_cast<fp16_t *>(out),
            reinterpret_cast<const fp16_t *>(in),
            pos_ids,
            sequence_length,
            head_count,
            head_dimension,
            theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(
            reinterpret_cast<bf16_t *>(out),
            reinterpret_cast<const bf16_t *>(in),
            pos_ids,
            sequence_length,
            head_count,
            head_dimension,
            theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
