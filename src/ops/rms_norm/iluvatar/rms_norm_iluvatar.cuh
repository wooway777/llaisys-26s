#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::iluvatar {

void rms_norm(
    std::byte *out,
    const std::byte *input,
    const std::byte *weight,
    llaisysDataType_t type,
    size_t rows,
    size_t features,
    float eps,
    llaisysStream_t stream);

} // namespace llaisys::ops::iluvatar
