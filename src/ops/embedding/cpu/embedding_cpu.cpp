#include "embedding_cpu.hpp"

#include "../../../utils.hpp"

#include <cstring>
#include <stdexcept>

namespace llaisys::ops::cpu {
void embedding(std::byte *out,
               const std::byte *index,
               const std::byte *weight,
               llaisysDataType_t dtype,//不使用模板, dtype switch, dtype 相关的数值运算, 只使用 dtype 对应的字节大小
               size_t num_index,// index 中有多少个索引，也就是输出行数 N               
               size_t vocab_size,// weight 有多少行，用于检查 index 是否越界 
               size_t dim) {// 每一行有多少个元素
    // reinterpret_cast：只重新解释同一段内存的类型，不执行数值转换；
    // 这里 index 原本是字节指针，但约定其实际内容是 int64_t 数组，因此转换为 int64_t* 读取索引。
    const auto *indices = reinterpret_cast<const int64_t *>(index);
    const size_t row_bytes = dim * llaisys::utils::dsize(dtype);//使用 dsize(dtype) 计算权重每行的字节数；

    for (size_t i = 0; i < num_index; i++) {
        const int64_t row = indices[i];
        // static_cast：执行有明确语义的数值/整数类型转换；
        // 这里先检查 row < 0，再转换为无符号 size_t，避免负数转换后变成巨大下标。
        if (row < 0 || static_cast<size_t>(row) >= vocab_size) {//对负索引和越界索引进行检查
            throw std::out_of_range("embedding: index out of range");
        }

        // row 已确认非负且合法，此处将 int64_t 转为 size_t 用于字节偏移计算。
        const std::byte *src = weight + static_cast<size_t>(row) * row_bytes;
        std::byte *dst = out + i * row_bytes;
        std::memcpy(dst, src, row_bytes);
    }
}
} // namespace llaisys::ops::cpu
