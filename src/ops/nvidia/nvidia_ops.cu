#include "nvidia_ops.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaisys::ops::nvidia {
namespace {

void check_cuda(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void check_launch(const char *what) {
    check_cuda(cudaGetLastError(), what);
}

inline dim3 grid_for(size_t n, int block = 256) {
    return dim3(static_cast<unsigned int>((n + block - 1) / block));
}

__device__ float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    int32_t exponent = (h >> 10) & 0x1f;
    uint32_t mantissa = h & 0x03ffu;

    uint32_t bits;
    if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(exponent + 127) << 23) | (mantissa << 13);
        }
    } else {
        bits = sign | (static_cast<uint32_t>(exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    return __uint_as_float(bits);
}

__device__ uint16_t f32_to_f16(float value) {
    uint32_t bits = __float_as_uint(value);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xff) - 127;
    uint32_t mantissa = bits & 0x7fffffu;

    if (exponent >= 16) {
        if (exponent == 128 && mantissa != 0) {
            return static_cast<uint16_t>(sign | 0x7e00u);
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exponent >= -14) {
        return static_cast<uint16_t>(sign | static_cast<uint16_t>((exponent + 15) << 10) | static_cast<uint16_t>(mantissa >> 13));
    }
    if (exponent >= -24) {
        mantissa |= 0x800000u;
        mantissa >>= static_cast<uint32_t>(-14 - exponent);
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(mantissa >> 13));
    }
    return sign;
}

__device__ float bf16_to_f32(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ uint16_t f32_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    uint32_t rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__device__ float read_float(const char *data, llaisysDataType_t dtype, size_t index) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return reinterpret_cast<const float *>(data)[index];
    case LLAISYS_DTYPE_F16:
        return f16_to_f32(reinterpret_cast<const uint16_t *>(data)[index]);
    case LLAISYS_DTYPE_BF16:
        return bf16_to_f32(reinterpret_cast<const uint16_t *>(data)[index]);
    default:
        return 0.0f;
    }
}

__device__ void write_float(char *data, llaisysDataType_t dtype, size_t index, float value) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        reinterpret_cast<float *>(data)[index] = value;
        return;
    case LLAISYS_DTYPE_F16:
        reinterpret_cast<uint16_t *>(data)[index] = f32_to_f16(value);
        return;
    case LLAISYS_DTYPE_BF16:
        reinterpret_cast<uint16_t *>(data)[index] = f32_to_bf16(value);
        return;
    default:
        return;
    }
}

__global__ void add_kernel(char *c, const char *a, const char *b, llaisysDataType_t dtype, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    write_float(c, dtype, i, read_float(a, dtype, i) + read_float(b, dtype, i));
}

__global__ void argmax_kernel(char *max_idx, char *max_val, const char *vals, llaisysDataType_t dtype, size_t n) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || n == 0) {
        return;
    }
    float best = read_float(vals, dtype, 0);
    int64_t best_idx = 0;
    for (size_t i = 1; i < n; i++) {
        float value = read_float(vals, dtype, i);
        if (value > best) {
            best = value;
            best_idx = static_cast<int64_t>(i);
        }
    }
    reinterpret_cast<int64_t *>(max_idx)[0] = best_idx;
    write_float(max_val, dtype, 0, best);
}

__global__ void embedding_kernel(char *out,
                                 const int64_t *index,
                                 const char *weight,
                                 llaisysDataType_t dtype,
                                 size_t rows,
                                 size_t width) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = rows * width;
    if (i >= total) {
        return;
    }
    size_t row = i / width;
    size_t col = i % width;
    int64_t src_row = index[row];
    write_float(out, dtype, i, read_float(weight, dtype, static_cast<size_t>(src_row) * width + col));
}

__global__ void linear_kernel(char *out,
                              const char *in,
                              const char *weight,
                              const char *bias,
                              llaisysDataType_t dtype,
                              size_t m,
                              size_t n,
                              size_t k) {
    size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * n;
    if (index >= total) {
        return;
    }
    size_t row = index / n;
    size_t col = index % n;
    float acc = bias ? read_float(bias, dtype, col) : 0.0f;
    for (size_t x = 0; x < k; x++) {
        acc += read_float(in, dtype, row * k + x) * read_float(weight, dtype, col * k + x);
    }
    write_float(out, dtype, index, acc);
}

__global__ void rms_norm_kernel(char *out,
                                const char *in,
                                const char *weight,
                                llaisysDataType_t dtype,
                                size_t rows,
                                size_t width,
                                float eps) {
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    float mean = 0.0f;
    for (size_t i = 0; i < width; i++) {
        float value = read_float(in, dtype, row * width + i);
        mean += value * value;
    }
    float inv = rsqrtf(mean / static_cast<float>(width) + eps);
    for (size_t i = 0; i < width; i++) {
        float value = read_float(in, dtype, row * width + i) * inv * read_float(weight, dtype, i);
        write_float(out, dtype, row * width + i, value);
    }
}

__global__ void rope_kernel(char *out,
                            const char *in,
                            const int64_t *pos_ids,
                            llaisysDataType_t dtype,
                            size_t seq,
                            size_t heads,
                            size_t head_dim,
                            float theta) {
    size_t half = head_dim / 2;
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = seq * heads * half;
    if (i >= total) {
        return;
    }
    size_t j = i % half;
    size_t head = (i / half) % heads;
    size_t token = i / (heads * half);
    size_t base = (token * heads + head) * head_dim;
    float angle = static_cast<float>(pos_ids[token]) / powf(theta, static_cast<float>(2 * j) / static_cast<float>(head_dim));
    float c = cosf(angle);
    float s = sinf(angle);
    float a = read_float(in, dtype, base + j);
    float b = read_float(in, dtype, base + half + j);
    write_float(out, dtype, base + j, a * c - b * s);
    write_float(out, dtype, base + half + j, b * c + a * s);
}

__global__ void self_attention_kernel(char *attn_val,
                                      const char *q,
                                      const char *k,
                                      const char *v,
                                      llaisysDataType_t dtype,
                                      size_t qlen,
                                      size_t nh,
                                      size_t nkvh,
                                      size_t hd,
                                      size_t kvlen,
                                      size_t dv,
                                      float scale) {
    size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = qlen * nh * dv;
    if (index >= total) {
        return;
    }
    size_t dv_i = index % dv;
    size_t head = (index / dv) % nh;
    size_t qi = index / (nh * dv);
    size_t group = nh / nkvh;
    size_t kh = head / group;
    size_t limit = kvlen - qlen + qi;

    float max_score = -1.0e30f;
    for (size_t kj = 0; kj <= limit; kj++) {
        float score = 0.0f;
        size_t q_base = (qi * nh + head) * hd;
        size_t k_base = (kj * nkvh + kh) * hd;
        for (size_t d = 0; d < hd; d++) {
            score += read_float(q, dtype, q_base + d) * read_float(k, dtype, k_base + d);
        }
        score *= scale;
        max_score = fmaxf(max_score, score);
    }

    float denom = 0.0f;
    for (size_t kj = 0; kj <= limit; kj++) {
        float score = 0.0f;
        size_t q_base = (qi * nh + head) * hd;
        size_t k_base = (kj * nkvh + kh) * hd;
        for (size_t d = 0; d < hd; d++) {
            score += read_float(q, dtype, q_base + d) * read_float(k, dtype, k_base + d);
        }
        denom += expf(score * scale - max_score);
    }

    float acc = 0.0f;
    for (size_t kj = 0; kj <= limit; kj++) {
        float score = 0.0f;
        size_t q_base = (qi * nh + head) * hd;
        size_t k_base = (kj * nkvh + kh) * hd;
        for (size_t d = 0; d < hd; d++) {
            score += read_float(q, dtype, q_base + d) * read_float(k, dtype, k_base + d);
        }
        float prob = expf(score * scale - max_score) / denom;
        acc += prob * read_float(v, dtype, (kj * nkvh + kh) * dv + dv_i);
    }
    write_float(attn_val, dtype, index, acc);
}

__global__ void swiglu_kernel(char *out, const char *gate, const char *up, llaisysDataType_t dtype, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float g = read_float(gate, dtype, i);
    float u = read_float(up, dtype, i);
    write_float(out, dtype, i, u * (g / (1.0f + expf(-g))));
}

__global__ void rearrange_kernel(char *out,
                                 const char *in,
                                 size_t first,
                                 size_t second,
                                 size_t inner,
                                 size_t elem_size,
                                 size_t total) {
    size_t dst = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst >= total) {
        return;
    }
    size_t i = dst / (second * inner);
    size_t rem = dst % (second * inner);
    size_t j = rem / inner;
    size_t rest = rem % inner;
    size_t src = (j * first + i) * inner + rest;
    for (size_t b = 0; b < elem_size; b++) {
        out[dst * elem_size + b] = in[src * elem_size + b];
    }
}

} // namespace

void add(tensor_t c, tensor_t a, tensor_t b) {
    size_t n = c->numel();
    if (n == 0) {
        return;
    }
    add_kernel<<<grid_for(n), 256>>>(reinterpret_cast<char *>(c->data()), reinterpret_cast<const char *>(a->data()), reinterpret_cast<const char *>(b->data()), c->dtype(), n);
    check_launch("cuda add");
}

void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    argmax_kernel<<<1, 1>>>(reinterpret_cast<char *>(max_idx->data()), reinterpret_cast<char *>(max_val->data()), reinterpret_cast<const char *>(vals->data()), vals->dtype(), vals->numel());
    check_launch("cuda argmax");
}

void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    size_t total = out->numel();
    if (total == 0) {
        return;
    }
    embedding_kernel<<<grid_for(total), 256>>>(reinterpret_cast<char *>(out->data()), reinterpret_cast<const int64_t *>(index->data()), reinterpret_cast<const char *>(weight->data()), out->dtype(), index->shape()[0], weight->shape()[1]);
    check_launch("cuda embedding");
}

void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    size_t total = out->numel();
    if (total == 0) {
        return;
    }
    linear_kernel<<<grid_for(total), 256>>>(reinterpret_cast<char *>(out->data()), reinterpret_cast<const char *>(in->data()), reinterpret_cast<const char *>(weight->data()), bias ? reinterpret_cast<const char *>(bias->data()) : nullptr, out->dtype(), in->shape()[0], weight->shape()[0], in->shape()[1]);
    check_launch("cuda linear");
}

void rearrange(tensor_t out, tensor_t in) {
    if (out->shape() == in->shape()) {
        check_cuda(cudaMemcpy(out->data(), in->data(), out->numel() * out->elementSize(), cudaMemcpyDeviceToDevice), "cuda rearrange memcpy");
        return;
    }
    size_t inner = 1;
    for (size_t i = 2; i < out->ndim(); i++) {
        inner *= out->shape()[i];
    }
    size_t total = out->numel();
    rearrange_kernel<<<grid_for(total), 256>>>(reinterpret_cast<char *>(out->data()), reinterpret_cast<const char *>(in->data()), out->shape()[0], out->shape()[1], inner, out->elementSize(), total);
    check_launch("cuda rearrange");
}

void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    size_t rows = in->shape()[0];
    if (rows == 0) {
        return;
    }
    rms_norm_kernel<<<grid_for(rows), 256>>>(reinterpret_cast<char *>(out->data()), reinterpret_cast<const char *>(in->data()), reinterpret_cast<const char *>(weight->data()), out->dtype(), rows, in->shape()[1], eps);
    check_launch("cuda rms_norm");
}

void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    size_t total = in->shape()[0] * in->shape()[1] * (in->shape()[2] / 2);
    if (total == 0) {
        return;
    }
    rope_kernel<<<grid_for(total), 256>>>(reinterpret_cast<char *>(out->data()), reinterpret_cast<const char *>(in->data()), reinterpret_cast<const int64_t *>(pos_ids->data()), out->dtype(), in->shape()[0], in->shape()[1], in->shape()[2], theta);
    check_launch("cuda rope");
}

void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    size_t total = attn_val->numel();
    if (total == 0) {
        return;
    }
    self_attention_kernel<<<grid_for(total), 256>>>(reinterpret_cast<char *>(attn_val->data()), reinterpret_cast<const char *>(q->data()), reinterpret_cast<const char *>(k->data()), reinterpret_cast<const char *>(v->data()), attn_val->dtype(), q->shape()[0], q->shape()[1], k->shape()[1], q->shape()[2], k->shape()[0], v->shape()[2], scale);
    check_launch("cuda self_attention");
}

void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    size_t n = out->numel();
    if (n == 0) {
        return;
    }
    swiglu_kernel<<<grid_for(n), 256>>>(reinterpret_cast<char *>(out->data()), reinterpret_cast<const char *>(gate->data()), reinterpret_cast<const char *>(up->data()), out->dtype(), n);
    check_launch("cuda swiglu");
}

} // namespace llaisys::ops::nvidia
