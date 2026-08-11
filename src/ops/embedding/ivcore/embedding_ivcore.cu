#include "embedding_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/embedding_nvidia.hpp"

namespace llaisys::ops::ivcore {
void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t rows, size_t vocab, size_t dim) {
    nvidia::embedding(out, index, weight, type, rows, vocab, dim);
}
} // namespace llaisys::ops::ivcore
