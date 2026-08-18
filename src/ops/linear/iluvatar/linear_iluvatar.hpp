#pragma once

#include "llaisys.h"
#include <cstddef>

namespace llaisys::ops::iluvatar {
void linear(std::byte *output,
            const std::byte *input,
            const std::byte *weight,
            const std::byte *bias,
            llaisysDataType_t dtype,
            size_t rows,
            size_t output_features,
            size_t input_features);
}
