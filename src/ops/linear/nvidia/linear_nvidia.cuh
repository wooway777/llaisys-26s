#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {

void linear(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    const std::byte *bias,
    llaisysDataType_t type,
    size_t rows,
    size_t in_features,
    size_t out_features,
    llaisysStream_t stream);

} // namespace llaisys::ops::nvidia
