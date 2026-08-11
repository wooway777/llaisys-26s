#include "argmax_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/argmax_nvidia.hpp"

namespace llaisys::ops::ivcore {
void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *vals, llaisysDataType_t type, size_t n) {
    nvidia::argmax(max_idx, max_val, vals, type, n);
}
} // namespace llaisys::ops::ivcore
