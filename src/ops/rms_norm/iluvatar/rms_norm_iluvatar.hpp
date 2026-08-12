#pragma once

#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::iluvatar {
void rmsNorm(std::byte *output,
             const std::byte *input,
             const std::byte *weight,
             llaisysDataType_t dtype,
             size_t rows,
             size_t columns,
             float epsilon);
}
