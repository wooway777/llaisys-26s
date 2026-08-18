#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {
void self_attention(std::byte *attn_val,
                    const std::byte *q,
                    const std::byte *k,
                    const std::byte *v,
                    llaisysDataType_t dtype,
                    float scale,
                    size_t qlen,
                    size_t kvlen,
                    size_t n_head,
                    size_t n_kv_head,
                    size_t q_head_dim,
                    size_t kv_head_dim);
} // namespace llaisys::ops::nvidia