#include "rope_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/rope_nvidia.hpp"

namespace llaisys::ops::ivcore {
void rope(std::byte *out, const std::byte *in, const std::byte *pos_ids, llaisysDataType_t type, float theta, size_t seq_len, size_t n_heads, size_t head_dim) {
    nvidia::rope(out, in, pos_ids, type, theta, seq_len, n_heads, head_dim);
}
} // namespace llaisys::ops::ivcore
