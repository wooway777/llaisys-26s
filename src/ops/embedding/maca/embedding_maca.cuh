#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::maca {
void embedding(std::byte *out, std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t size, size_t weight_size);
}
