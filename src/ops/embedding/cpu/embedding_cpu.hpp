#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
void embedding(
    std::byte *out,
    const std::byte *index,
    const std::byte *weight,
    llaisysDataType_t dtype,
    size_t n,
    size_t hidden);
} // namespace llaisys::ops::cpu