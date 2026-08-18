#pragma once

#include "llaisys.h"
#include <cstddef>
#include <cstdint>

namespace llaisys::ops::iluvatar {
void rope(std::byte *output,
          const std::byte *input,
          const int64_t *position_ids,
          llaisysDataType_t dtype,
          size_t sequence_length,
          size_t heads,
          size_t head_dimension,
          float theta);
}
