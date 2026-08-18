#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::iluvatar {

void add(std::byte *output,
         const std::byte *left,
         const std::byte *right,
         llaisysDataType_t dtype,
         size_t numel);

} // namespace llaisys::ops::iluvatar
