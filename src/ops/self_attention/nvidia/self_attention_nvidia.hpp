#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {

void self_attention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    llaisysDataType_t type,
    size_t query_len,
    size_t total_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t head_dim,
    size_t value_dim,
    float scale);

} // namespace llaisys::ops::nvidia
