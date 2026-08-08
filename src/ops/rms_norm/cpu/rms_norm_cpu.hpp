#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
void rms_norm(std::byte* out, std::byte* in, std::byte* weight, float eps, llaisysDataType_t type, size_t in_dim, size_t hidden_dim);
}