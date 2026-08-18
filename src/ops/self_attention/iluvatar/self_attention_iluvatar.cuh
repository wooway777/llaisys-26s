#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::iluvatar {

void self_attention(
    std::byte *out,
    const std::byte *query,
    const std::byte *key,
    const std::byte *value,
    llaisysDataType_t type,
    size_t query_len,
    size_t kv_len,
    size_t num_heads,
    size_t num_kv_heads,
    size_t query_dim,
    size_t value_dim,
    float scale,
    llaisysStream_t stream);

} // namespace llaisys::ops::iluvatar
