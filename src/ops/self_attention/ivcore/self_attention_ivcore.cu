#include "self_attention_ivcore.hpp"

// Iluvatar 智铠100（CoreX SDK）与 CUDA 兼容：同一套 CUDA 内核源码由 CoreX clang（-x ivcore）编译运行。
#include "../nvidia/self_attention_nvidia.hpp"

namespace llaisys::ops::ivcore {
void self_attention(std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v, llaisysDataType_t type, float scale, size_t seq_len, size_t n_head, size_t n_kv_head, size_t total_len, size_t d, size_t dv) {
    nvidia::self_attention(out, q, k, v, type, scale, seq_len, n_head, n_kv_head, total_len, d, dv);
}
} // namespace llaisys::ops::ivcore
