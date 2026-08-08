#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
void rope(std::byte* out, std::byte* in, std::byte* pos_ids, float theta, llaisysDataType_t type, size_t seq_len, size_t n_head, size_t d);
}