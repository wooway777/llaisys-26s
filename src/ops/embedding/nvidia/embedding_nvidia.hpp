#pragma once

#include "llaisys.h"

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t dtype,
               size_t nindex, size_t vocab_size, size_t hidden_size);
}
