#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::metax {

void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t n,
    size_t hidden,
    llaisysStream_t stream);

} // namespace llaisys::ops::metax
