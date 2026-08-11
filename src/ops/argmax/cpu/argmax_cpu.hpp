#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
void argmax(std::byte *max_val, std::byte *max_idx, const std::byte *vals, llaisysDataType_t type, size_t numel);
}
