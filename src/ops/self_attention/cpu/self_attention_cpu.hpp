#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
// Causal self-attention with grouped-query attention (GQA).
//   q:    [qlen,  nh,    dk]
//   k:    [kvlen, nkvh,  dk]
//   v:    [kvlen, nkvh,  dv]
//   out:  [qlen,  nh,    dv]
// Causal mask allows key j for query i when j <= i + (kvlen - qlen).
void self_attention(std::byte *out, const std::byte *q, const std::byte *k,
                    const std::byte *v, llaisysDataType_t type, float scale,
                    size_t qlen, size_t kvlen, size_t nh, size_t nkvh,
                    size_t dk, size_t dv);
} // namespace llaisys::ops::cpu
