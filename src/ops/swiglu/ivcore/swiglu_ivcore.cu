#include "swiglu_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/swiglu_nvidia.hpp"

namespace llaisys::ops::ivcore {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up, llaisysDataType_t type, size_t numel) {
    nvidia::swiglu(out, gate, up, type, numel);
}
} // namespace llaisys::ops::ivcore
