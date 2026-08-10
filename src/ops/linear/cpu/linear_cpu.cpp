#include "linear_cpu.hpp"

#include "../../../utils.hpp"

#include <algorithm>
#undef __C
#include <immintrin.h>
#define __C extern "C"
#include <thread>
#include <vector>

namespace {

inline float horizontal_sum(__m256 values) {
    const __m128 low = _mm256_castps256_ps128(values);
    const __m128 high = _mm256_extractf128_ps(values, 1);
    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

template <typename T>
float dot_product(const T *input, const T *weight, size_t size) {
    size_t index = 0;
    __m256 vector_sum = _mm256_setzero_ps();

    if constexpr (std::is_same_v<T, float>) {
        for (; index + 8 <= size; index += 8) {
            const __m256 input_values = _mm256_loadu_ps(input + index);
            const __m256 weight_values = _mm256_loadu_ps(weight + index);
            vector_sum = _mm256_fmadd_ps(input_values, weight_values, vector_sum);
        }
    } else if constexpr (std::is_same_v<T, llaisys::bf16_t>) {
        for (; index + 8 <= size; index += 8) {
            const auto *input_bits = reinterpret_cast<const __m128i *>(input + index);
            const auto *weight_bits = reinterpret_cast<const __m128i *>(weight + index);
            __m256i input_wide = _mm256_cvtepu16_epi32(_mm_loadu_si128(input_bits));
            __m256i weight_wide = _mm256_cvtepu16_epi32(_mm_loadu_si128(weight_bits));
            input_wide = _mm256_slli_epi32(input_wide, 16);
            weight_wide = _mm256_slli_epi32(weight_wide, 16);
            const __m256 input_values = _mm256_castsi256_ps(input_wide);
            const __m256 weight_values = _mm256_castsi256_ps(weight_wide);
            vector_sum = _mm256_fmadd_ps(input_values, weight_values, vector_sum);
        }
    } else if constexpr (std::is_same_v<T, llaisys::fp16_t>) {
        for (; index + 8 <= size; index += 8) {
            const auto *input_bits = reinterpret_cast<const __m128i *>(input + index);
            const auto *weight_bits = reinterpret_cast<const __m128i *>(weight + index);
            const __m256 input_values = _mm256_cvtph_ps(_mm_loadu_si128(input_bits));
            const __m256 weight_values = _mm256_cvtph_ps(_mm_loadu_si128(weight_bits));
            vector_sum = _mm256_fmadd_ps(input_values, weight_values, vector_sum);
        }
    }

    float result = horizontal_sum(vector_sum);
    for (; index < size; ++index) {
        result += llaisys::utils::cast<float>(input[index])
                * llaisys::utils::cast<float>(weight[index]);
    }
    return result;
}

} // namespace

template <typename T>
void linear_(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t rows,
    size_t in_features,
    size_t out_features) {
    const size_t task_count = rows * out_features;
    const size_t operation_count = task_count * in_features;
    const size_t hardware_threads = std::max(1u, std::thread::hardware_concurrency());
    const size_t thread_count = operation_count < 1000000
                                  ? 1
                                  : std::min(task_count, hardware_threads);

    auto worker = [&](size_t begin, size_t end) {
        for (size_t task = begin; task < end; ++task) {
            const size_t row = task / out_features;
            const size_t out_feature = task % out_features;
            const T *input_row = in + row * in_features;
            const T *weight_row = weight + out_feature * in_features;

            float accumulator = dot_product(input_row, weight_row, in_features);
            if (bias != nullptr) {
                accumulator += llaisys::utils::cast<float>(bias[out_feature]);
            }
            out[task] = llaisys::utils::cast<T>(accumulator);
        }
    };

    if (thread_count == 1) {
        worker(0, task_count);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(thread_count);
    const size_t tasks_per_thread = (task_count + thread_count - 1) / thread_count;

    for (size_t thread = 0; thread < thread_count; ++thread) {
        const size_t begin = thread * tasks_per_thread;
        const size_t end = std::min(task_count, begin + tasks_per_thread);
        if (begin < end) {
            workers.emplace_back(worker, begin, end);
        }
    }

    for (auto &thread : workers) {
        thread.join();
    }
}

namespace llaisys::ops::cpu {

void linear(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t dtype,
    size_t rows,
    size_t in_features,
    size_t out_features) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            bias == nullptr
                ? nullptr
                : reinterpret_cast<const float *>(bias),
            rows,
            in_features,
            out_features);

    case LLAISYS_DTYPE_F16:
        return linear_(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            bias == nullptr
                ? nullptr
                : reinterpret_cast<const llaisys::fp16_t *>(bias),
            rows,
            in_features,
            out_features);

    case LLAISYS_DTYPE_BF16:
        return linear_(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            bias == nullptr
                ? nullptr
                : reinterpret_cast<const llaisys::bf16_t *>(bias),
            rows,
            in_features,
            out_features);

    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
