#pragma once
#include "llaisys.h"

#include <cstddef>
#include <cstdint>

namespace llaisys::ops::cpu {
// Copy data from `in` (arbitrary strides) into contiguous `out` (same shape).
//   out: contiguous destination, in: source with strides `strides`.
void rearrange(std::byte *out, const std::byte *in, llaisysDataType_t type,
               const size_t *shape, const ptrdiff_t *strides, size_t ndim);
} // namespace llaisys::ops::cpu
