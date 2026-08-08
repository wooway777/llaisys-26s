#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
void self_attention(std::byte *attn_val, std::byte *q, std::byte *k, std::byte *v, llaisysDataType_t type, float scale, size_t seq_len, size_t n_head, size_t nkv_head, size_t d, size_t dv, size_t total_len);
}
