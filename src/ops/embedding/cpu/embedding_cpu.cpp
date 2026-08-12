#include "embedding_cpu.hpp"
#include "../../cpu_common.hpp"

namespace llaisys::ops::cpu {
namespace {

// embedding: out[i] = weight[idx[i]]，本质是查表行拷贝，无需数学运算
template <typename T>
void embedding_(std::byte *out, const std::byte *index, const std::byte *weight, size_t M, size_t D) {
    T *o = reinterpret_cast<T *>(out);
    const int64_t *idx = reinterpret_cast<const int64_t *>(index);
    const T *w = reinterpret_cast<const T *>(weight);
    for (size_t i = 0; i < M; i++) {
        const T *src = w + idx[i] * D;   // 取第 idx[i] 行
        T *dst = o + i * D;
        for (size_t j = 0; j < D; j++) dst[j] = src[j];
    }
}

} // namespace

void embedding(std::byte *out, const std::byte *index, const std::byte *weight, llaisysDataType_t type, size_t M, size_t D) {
    CPU_DISPATCH(type, embedding_, out, index, weight, M, D);
}

} // namespace llaisys::ops::cpu
