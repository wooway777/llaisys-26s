#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               size_t index_count, size_t vocab_size, size_t embedding_dim,
               size_t element_size);
}
