#include "linear_cpu.hpp"

#include "../../../utils.hpp"

template <typename T>
void linear_(
  T *out,
  const T *in,
  const T *weight,
  const T *bias,
  size_t rows,
  size_t in_features,
  size_t out_features
) {
  // for (size_t row = 0; row < rows; row++) {
  //   for (size_t out_col = 0; out_col < out_features; out_col++) {
  #pragma omp parallel for collapse(2)
  for (ptrdiff_t row = 0; row < static_cast<ptrdiff_t>(rows); ++row) {
      for (ptrdiff_t out_col = 0; out_col < static_cast<ptrdiff_t>(out_features); ++out_col) {
      float sum = bias == nullptr ? 0.0f : llaisys::utils::cast<float>(bias[static_cast<size_t>(out_col)]);
      const T *input_row = in + static_cast<size_t>(row) * in_features;
      const T *weight_row = weight + static_cast<size_t>(out_col) * in_features;
      for (size_t k = 0; k < in_features; k++) {
        sum += llaisys::utils::cast<float>(input_row[k]) * llaisys::utils::cast<float>(weight_row[k]);
      }
      out[static_cast<size_t>(row) * out_features + static_cast<size_t>(out_col)] = llaisys::utils::cast<T>(sum);
    }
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
    size_t out_features
) {
  switch (dtype) {
      case LLAISYS_DTYPE_F32:
          return linear_(
              reinterpret_cast<float *>(out),
              reinterpret_cast<const float *>(in),
              reinterpret_cast<const float *>(weight),
              reinterpret_cast<const float *>(bias),
              rows,
              in_features,
              out_features);
      case LLAISYS_DTYPE_F16:
          return linear_(
              reinterpret_cast<llaisys::fp16_t *>(out),
              reinterpret_cast<const llaisys::fp16_t *>(in),
              reinterpret_cast<const llaisys::fp16_t *>(weight),
              reinterpret_cast<const llaisys::fp16_t *>(bias),
              rows,
              in_features,
              out_features);
      case LLAISYS_DTYPE_BF16:
          return linear_(
              reinterpret_cast<llaisys::bf16_t *>(out),
              reinterpret_cast<const llaisys::bf16_t *>(in),
              reinterpret_cast<const llaisys::bf16_t *>(weight),
              reinterpret_cast<const llaisys::bf16_t *>(bias),
              rows,
              in_features,
              out_features);
      default:
          EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
  }
}

} // namespace llaisys::ops::cpu