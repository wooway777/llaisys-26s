#pragma once

#include <cstddef>
#include <cstdint>

namespace llaisys::ops::metax {

void embedding(std::byte *output,
               const int64_t *indices,
               const std::byte *weight,
               size_t index_count,
               size_t weight_rows,
               size_t row_bytes);

} // namespace llaisys::ops::metax
