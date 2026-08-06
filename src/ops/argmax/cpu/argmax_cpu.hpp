#pragma once
#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::cpu {
// CPU 后端 argmax 声明
// 参数: max_idx_out (i64*), max_val_out (同 vals dtype*), vals (输入指针), dtype, numel
// 注意 max_idx 和 max_val 的 dtype 不同——调用方按 dtype 解释 max_val_out 指向的字节
void argmax(std::byte *max_idx_out, std::byte *max_val_out, const std::byte *vals,
            llaisysDataType_t dtype, size_t numel);
}