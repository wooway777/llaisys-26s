#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {
void rope(std::byte *out,
          const std::byte *in,
          const std::byte *pos_ids,
          llaisysDataType_t dtype,
          float theta,
          size_t seqlen,
          size_t n_kv_head,
          size_t head_dim);
} // namespace llaisys::ops::nvidia