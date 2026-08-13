#pragma once
#include "llaisys.h"

#include <cstddef>
#include <cstdint>

namespace llaisys::ops::cpu {
// Rotary Position Embedding.
//   in/out: [seqlen, nhead, d] (contiguous), pos_ids: [seqlen] int64.
void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids,
          llaisysDataType_t type, size_t seqlen, size_t nhead, size_t d, float theta);
} // namespace llaisys::ops::cpu
