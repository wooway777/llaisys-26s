#pragma once

#include "llaisys.h"

#include <cstddef>

namespace llaisys::ops::nvidia {

void add(std::byte *out, const std::byte *a, const std::byte *b,
         llaisysDataType_t dtype, size_t numel, llaisysStream_t stream);

void argmax(std::byte *max_idx, std::byte *max_val, const std::byte *values,
            llaisysDataType_t dtype, size_t numel, llaisysStream_t stream);

void embedding(std::byte *out, const std::byte *index, const std::byte *weight,
               llaisysDataType_t dtype, size_t index_count, size_t embedding_dim,
               size_t weight_rows, llaisysStream_t stream);

void linear(std::byte *out, const std::byte *input, const std::byte *weight,
            const std::byte *bias, llaisysDataType_t dtype, size_t rows,
            size_t inner_dim, size_t out_dim, int device_id, llaisysStream_t stream);

void rmsNorm(std::byte *out, const std::byte *input, const std::byte *weight,
             float eps, llaisysDataType_t dtype, size_t rows, size_t cols,
             llaisysStream_t stream);

void rope(std::byte *out, const std::byte *input, const std::byte *position_ids,
          float theta, llaisysDataType_t dtype, size_t seq_len, size_t heads,
          size_t head_dim, llaisysStream_t stream);

void selfAttention(std::byte *out, const std::byte *query, const std::byte *key,
                   const std::byte *value, llaisysDataType_t dtype, float scale,
                   size_t seq_len, size_t heads, size_t kv_heads, size_t key_dim,
                   size_t value_dim, size_t total_len, llaisysStream_t stream);

void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            llaisysDataType_t dtype, size_t numel, llaisysStream_t stream);

} // namespace llaisys::ops::nvidia
