#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {

void rope(
    std::byte *out,
    const std::byte *input,
    const std::byte *pos_ids,
    llaisysDataType_t type,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta);

} // namespace llaisys::ops::cpu
