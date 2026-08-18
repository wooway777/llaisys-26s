#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstdint>
#include <cstring>

namespace llaisys::ops::cpu {

void embedding(
  std::byte *out,
  const std::byte *index,
  const std::byte *weight,
  llaisysDataType_t dtype,
  size_t nindex,
  size_t vocab_size,
  size_t hidden_size
) {
  const auto *indices = reinterpret_cast<const int64_t *>(index);
  const size_t row_bytes = hidden_size * llaisys::utils::dsize(dtype);
  for (size_t i = 0; i < nindex; i++) {
    const int64_t row = indices[i];
    CHECK_ARGUMENT(row >= 0 && static_cast<size_t>(row) < vocab_size, "embedding index out of range");
    std::memcpy(
      out + i * row_bytes,
      weight + static_cast<size_t>(row) * row_bytes,
      row_bytes
    );
  }
}

}  // namespace llaisys::ops::cpu