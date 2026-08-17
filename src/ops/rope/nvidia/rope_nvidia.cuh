#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids,
          llaisysDataType_t dtype, llaisysDataType_t pos_dtype,
          float theta, size_t seqlen, size_t nhead, size_t d);
}
