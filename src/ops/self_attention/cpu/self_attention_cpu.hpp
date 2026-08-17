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
    size_t query_length,
    size_t kv_length,
    size_t query_head_count,
    size_t kv_head_count,
    size_t key_dimension,
    size_t value_dimension,
    float scale);

} // namespace llaisys::ops::cpu
