#pragma once

#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::iluvatar {
void swiglu(std::byte *output,
            const std::byte *gate,
            const std::byte *up,
            llaisysDataType_t dtype,
            size_t numel);
}
