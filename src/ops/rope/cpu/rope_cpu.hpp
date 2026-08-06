#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
// 三个尺寸的含义（对应 3D 张量 [seqlen, n_kv_head, head_dim]）：
//   seqlen    —— 最外层（axis 0），token 数；
//   n_kv_head —— 中间层（axis 1），注意力头数（KV 头数，GQA 下可能与 Q 头数不同）；
//   head_dim  —— 最内层（axis 2），每头的特征维 d，必须是偶数。
void rope(std::byte *out,
          const std::byte *in,
          const std::byte *pos_ids,
          llaisysDataType_t dtype,
          float theta,
          size_t seqlen,
          size_t n_kv_head,
          size_t head_dim);
} // namespace llaisys::ops::cpu