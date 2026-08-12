#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {
void argmax(std::byte *max_idx_out, std::byte *max_val_out, const std::byte *vals,
            llaisysDataType_t dtype, size_t numel);
} // namespace llaisys::ops::nvidia