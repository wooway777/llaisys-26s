#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {

void self_attention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    llaisysDataType_t dtype,
    size_t query_len,
    size_t total_len,
    size_t num_query_heads,
    size_t num_kv_heads,
    size_t qk_dim,
    size_t value_dim,
    float scale);

} // namespace llaisys::ops::cpu
