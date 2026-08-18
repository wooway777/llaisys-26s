#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::iluvatar {

void rope(
    std::byte *out,
    const std::byte *input,
    const std::byte *pos_ids,
    llaisysDataType_t type,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    float theta,
    llaisysStream_t stream);

} // namespace llaisys::ops::iluvatar
