#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::iluvatar {
void rearrange(std::byte *out, const std::byte *in, llaisysDataType_t type,
               const size_t *shape, const ptrdiff_t *strides, size_t ndim);
} // namespace llaisys::ops::iluvatar
