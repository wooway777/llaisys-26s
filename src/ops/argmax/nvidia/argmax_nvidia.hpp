#pragma once
#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::nvidia {
void argmax(std::byte *max_val, std::byte *max_idx, const std::byte *vals, llaisysDataType_t type, size_t numel);
}