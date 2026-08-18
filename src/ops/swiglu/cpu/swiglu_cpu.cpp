// ============ SwiGLU CPU 实现 ============
//
// 一、算子定义与背景（element-wise / 逐元素）
// ----------------------------------------
// 要讲清楚 SwiGLU，必须先讲 GLU 和 Swish，三者是"套娃"关系。
//
// 1) GLU（Gated Linear Unit，门控线性单元）
//    核心思想：两条路并行——一条做"门控"（决定放行多少），一条做"内容"（被放行的信息），
//    最后把门控值和内容逐元素相乘。
//    在算子层面，输入就是两个同形状张量 gate 和 up：
//        GLU(gate, up) = sigmoid(gate) ⊙ up
//    sigmoid(gate) ∈ (0,1) 是每个位置的"软开关"：gate 越大，开得越足；gate 越负，关得越死。
//
// 2) Swish（自门控激活函数）
//    Swish(x) = x * sigmoid(x)
//    特点：x>0 时近似线性（不截断正值），x<0 时软性趋零（不像 ReLU 硬截断），
//    全程平滑可微，梯度不会突然消失，训练比 sigmoid/ReLU 更稳定。
//
// 3) SwiGLU（Swish-Gated Linear Unit）
//    把 GLU 里的 sigmoid 门控换成 Swish 门控：
//        SwiGLU(gate, up) = Swish(gate) ⊙ up
//                         = ( gate ⊙ sigmoid(gate) ) ⊙ up
//                         = up[i] * ( gate[i] * sigmoid(gate[i]) )
//                         = up[i] * ( gate[i] / (1 + exp(-gate[i])) )
//
//    注意"逐元素"三个字：gate、up、out 三个张量形状完全相同，运算在每一个
//    对应位置上独立进行，没有任何跨位置、跨通道的累加或矩阵乘。
//    因此后端接口只需要一个 numel（元素总数），用一维扁平下标遍历即可，
//    不需要像 rms_norm 那样按行/列扫描，也不需要像 linear 那样传 M/K/N。
//
// 4) 在 LLM 中的角色
//    SwiGLU 是现代大语言模型 FFN（Feed-Forward Network）层的核心激活函数。
//    为什么选它而不是 ReLU/GLU：
//      - 相比 ReLU（硬性置零、负值全砍、梯度硬断），SwiGLU 的门控是"软"的
//        （连续可微）。
//      - 相比原始 GLU（sigmoid 门控），SwiGLU 的 Swish 门控在正值区近似线性、
//        不饱和，信息损失更小，深层网络训练更稳定。
//
// 二、各种"乘法"记号速查
// ----------------------------------------
// 1) 元素积 / Hadamard 积（element-wise / Hadamard product）
//    记号：A ⊙ B   或   A * B（编程语言里通常就是 *）
//    定义：A、B 同形状，(A ⊙ B)[i,j] = A[i,j] * B[i,j]，逐位置相乘，结果形状不变。
//    本算子就是 Hadamard 积。

// 2) 矩阵乘（matrix multiplication / matmul）
//    记号：A @ B（Python） 或   AB（数学并置）
//    定义：A 形状 [M,K]，B 形状 [K,N]，结果 [M,N]，(AB)[i,j] = Σ_k A[i,k] * B[k,j]。
//    要求"内维" K 相等，结果形状取"外维"。
//    注意：矩阵乘的数学记号是 AB 或 A·B，不是 A⊗B。⊗ 是完全不同的运算。
//    本算子不涉及；linear 算子是矩阵乘的典型例子。

// 3) 矩阵-向量乘（matrix-vector product）
//    记号：A v   或   A·v
//    定义：A 形状 [M,K]，v 形状 [K]，结果 [M]，(Av)[i] = Σ_k A[i,k] * v[k]。
//    本质是矩阵乘的特例（右操作数是列向量），结果降一维。

// 4) 向量点积 / 内积（dot product / inner product）
//    记号：a · b   或   <a, b>   或   a^T b
//    定义：a、b 同长度，a · b = Σ_i a[i] * b[i]，结果是"一个标量"。
//    本质：行向量与列向量的矩阵乘特例。

// 5) 向量叉积（cross product）
//    记号：a × b
//    定义：仅 3 维。结果是一个与 a、b 都正交的向量，模长 |a||b|sinθ。
//    注意：中文物理教材有时把叉积叫"外积"，但线性代数里的"外积"是第 6 条。

// 6) 外积 / 张量积（outer product / tensor product）
//    记号：a ⊗ b   或   a b^T
//    定义：a 形状 [M]，b 形状 [N]，结果 [M,N]，(a ⊗ b)[i,j] = a[i] * b[j]。
//    推广：两个矩阵的 Kronecker 积也记作 A ⊗ B，结果尺寸膨胀，与矩阵乘完全不同。

// 7) 标量乘（scalar multiplication）
//    记号：c * A   或   c A
//    定义：标量 c 与张量 A 每个元素相乘，形状不变。

// 一句话区分：看"形状"和"记号"。
//   - 形状不变、逐位置相乘          → Hadamard 积  ⊙ / *
//   - 内维对齐、外维做结果、有累加   → 矩阵乘        @ / AB
//   - 结果是标量                    → 点积          · / <a,b>
//   - 3 维向量 → 3 维向量           → 叉积          ×
//   - 向量 → 矩阵                   → 外积/张量积   ⊗ / a b^T
//   - 矩阵 → 更大的矩阵             → Kronecker 积  ⊗
//



#include "swiglu_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

namespace {
template <typename T>
void swiglu_(T *out, const T *gate, const T *up, size_t numel) {
    for (size_t i = 0; i < numel; i++) {
        const float g = llaisys::utils::cast<float>(gate[i]);
        const float u = llaisys::utils::cast<float>(up[i]);
        // Swish(g) = g * sigmoid(g) = g / (1 + exp(-g))。
        const float swish = g / (1.0f + std::exp(-g));
        // out[i] = up[i] ⊙ Swish(gate[i]) —— Hadamard 积的单点情形。
        out[i] = llaisys::utils::cast<T>(u * swish);
    }
}
} // namespace

namespace llaisys::ops::cpu {
void swiglu(std::byte *out,
            const std::byte *gate,
            const std::byte *up,
            llaisysDataType_t dtype,
            size_t numel) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return swiglu_(reinterpret_cast<float *>(out),
                       reinterpret_cast<const float *>(gate),
                       reinterpret_cast<const float *>(up),
                       numel);
    case LLAISYS_DTYPE_F16:
        return swiglu_(reinterpret_cast<llaisys::fp16_t *>(out),
                       reinterpret_cast<const llaisys::fp16_t *>(gate),
                       reinterpret_cast<const llaisys::fp16_t *>(up),
                       numel);
    case LLAISYS_DTYPE_BF16:
        return swiglu_(reinterpret_cast<llaisys::bf16_t *>(out),
                       reinterpret_cast<const llaisys::bf16_t *>(gate),
                       reinterpret_cast<const llaisys::bf16_t *>(up),
                       numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}
} // namespace llaisys::ops::cpu
