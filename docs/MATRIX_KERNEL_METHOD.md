# 从矩阵公式到 CPU Kernel：循环、转置与线性寻址的方法论

> 本文的目标不是逐行解释某一个算子，而是沉淀一套可复用的方法：面对 `linear`、`self_attention` 等矩阵类算子时，如何从数学公式开始，推导循环变量、公共求和维度和连续数组中的线性地址，最终写出正确的 CPU kernel。
>
> 核心原则：**先写 shape，再写多维下标，再写数学公式，再推导 stride 和线性地址；最后才写循环与指针代码。**

---

## 1. 为什么矩阵 kernel 容易写错

矩阵计算本身的公式通常不难。例如：

```text
C = AB
```

或者 Attention 中的：

```text
Score = QKᵀ
Output = softmax(Score)V
```

难点出现在实现层：程序最终面对的不是数学矩阵，而是一段一维连续内存和几个裸指针：

```cpp
const T *a;
const T *b;
T *out;
```

此时必须同时正确回答四个问题：

1. 当前要计算的输出元素在数学上是什么，例如 `C[i, j]`？
2. 它依赖哪些输入元素，例如 `A[i, k]`、`B[k, j]`？
3. 每个多维元素在连续内存中的线性偏移是多少？
4. 哪一个维度是需要累加的公共维度，因此应当放在最内层循环？

如果直接从 `a[...]`、`b[...]` 开始写，往往会遗漏某个 stride，或者把逻辑上的转置误写成物理数组的错误索引。

---

## 2. 通用工作流：先纸面推导，再落地为代码

实现矩阵类算子时，建议严格按下面顺序进行。

```text
第 1 步：写出所有输入和输出的 shape。
第 2 步：给每一个维度取有语义的名字。
第 3 步：写出一个输出元素的数学公式。
第 4 步：找出该公式的公共求和维度。
第 5 步：写出每个 Tensor 的 stride。
第 6 步：把数学下标转换成线性偏移。
第 7 步：把输出坐标放在外层，把求和维度放在内层。
第 8 步：检查转置、广播、分组、mask、cache 等额外规则。
第 9 步：最后才写指针、dtype 分发和模板。
```

其中最重要的是第 3、4、5、6 步。循环本身只是公式和寻址规则的翻译结果。

---

## 3. 连续数组的线性寻址

本工程的大多数 CPU kernel 要求输入 Tensor 连续。例如 `self_attention` 的入口中有：

```cpp
ASSERT(attn_val->isContiguous()
       && q->isContiguous()
       && k->isContiguous()
       && v->isContiguous(),
       "self_attention: all tensors must be contiguous.");
```

对于连续、行优先（row-major）数组，最后一个维度变化最快。

### 3.1 二维数组

```text
A: [M, N]
```

逻辑元素：

```text
A[i, j]
```

stride：

```text
stride(A) = [N, 1]
```

线性偏移：

```text
offset(A[i, j]) = i * N + j
```

### 3.2 三维数组

```text
X: [D0, D1, D2]
```

逻辑元素：

```text
X[i0, i1, i2]
```

stride：

```text
stride(X) = [D1 * D2, D2, 1]
```

线性偏移：

```text
offset(X[i0, i1, i2])
    = i0 * D1 * D2
    + i1 * D2
    + i2
```

### 3.3 通用公式

对于 `n` 维连续 Tensor：

```text
X: [D0, D1, ..., Dn-1]
```

元素：

```text
X[i0, i1, ..., in-1]
```

线性偏移：

```text
offset(X)
    = i0 * stride[0]
    + i1 * stride[1]
    + ...
    + in-1 * stride[n-1]
```

因此，所谓“基址寻址”就是：

```text
元素地址 = base address + linear offset × sizeof(element)
```

在 C++ 已经将指针转换成 `T*` 时，数组下标 `ptr[offset]` 会自动按 `sizeof(T)` 计算字节偏移，所以代码通常只写元素偏移即可。

---

## 4. 普通矩阵乘法：从公式到三层循环

## 4.1 先写 shape

设：

```text
A: [M, K]
B: [K, N]
C: [M, N]
```

维度检查是：

```text
A 的最后一维 K == B 的最外一维 K
```

这正是矩阵相乘的前提。

## 4.2 再写一个输出元素

```text
C[i, j] = Σₖ A[i, k] × B[k, j]
```

这里三个索引的职责非常清晰：

| 索引 | 含义 |
|---|---|
| `i` | 输出矩阵 C 的行；同时选择 A 的一行 |
| `j` | 输出矩阵 C 的列；同时选择 B 的一列 |
| `k` | A 的列与 B 的行共同拥有的求和维度 |

因此，不能仅记忆“矩阵乘法有三层循环”；应理解为：

> `i` 与 `j` 决定正在计算哪个输出元素，`k` 决定为了得到该输出元素要累加哪一对输入元素。

## 4.3 将多维下标转为地址

```text
A[i, k] → i * K + k
B[k, j] → k * N + j
C[i, j] → i * N + j
```

## 4.4 最后写循环

```cpp
for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
        float sum = 0.0f;

        for (size_t k = 0; k < K; ++k) {
            sum += A[i * K + k] * B[k * N + j];
        }

        C[i * N + j] = sum;
    }
}
```

循环顺序直接来自数学公式：

```text
外两层：遍历所有输出元素 C[i, j]
最内层：遍历该输出元素的公共求和维度 k
```

---

## 5. 例子一：`linear` 如何实现逻辑转置矩阵乘法

当前线性层的逻辑 shape 是：

```text
in:     [M, K]
weight: [N, K]
out:    [M, N]
```

数学上：

```text
out = in × weightᵀ
```

因为：

```text
in:       [M, K]
weightᵀ:  [K, N]
out:      [M, N]
```

所以一个输出元素是：

```text
out[row, out_feature]
    = Σ_in_feature
        in[row, in_feature]
        × weight[out_feature, in_feature]
```

请注意：数学上写的是 `weightᵀ[in_feature, out_feature]`，但物理内存保存的是原始：

```text
weight[out_feature, in_feature]
```

因此其地址仍是：

```text
offset(weight[out_feature, in_feature])
    = out_feature * K + in_feature
```

对应 `src/ops/linear/cpu/linear_cpu.cpp` 中的核心代码：

```cpp
for (size_t row = 0; row < rows; row++) {
    for (size_t out_feature = 0;
         out_feature < out_features;
         out_feature++) {

        float sum = 0.0f;

        for (size_t in_feature = 0;
             in_feature < in_features;
             in_feature++) {

            const float input_value = llaisys::utils::cast<float>(
                in[row * in_features + in_feature]);

            const float weight_value = llaisys::utils::cast<float>(
                weight[out_feature * in_features + in_feature]);

            sum += input_value * weight_value;
        }

        out[row * out_features + out_feature] =
            llaisys::utils::cast<T>(sum);
    }
}
```

这说明一个重要方法论：

> 数学上的转置不等于必须创建一个物理转置后的新数组。若访问公式能直接用原始数组下标表达，就应只改变索引解释，而不是复制数据。

---

## 6. 例子二：Self-Attention 是两次矩阵乘法

当前 Self-Attention 的 shape 由 `src/ops/self_attention/op.cpp` 定义：

```text
Q: [qlen,  n_head,    d]
K: [kvlen, n_kv_head, d]
V: [kvlen, n_kv_head, dv]
O: [qlen,  n_head,    dv]
```

完整公式：

```text
O = softmax(QKᵀ × scale) V
```

对一个固定的 Query head，它可以分解为两次矩阵乘法：

```text
第一步：Score = Q_query × K_kvᵀ
第二步：Output = softmax(Score) × V_kv
```

这两个“矩阵乘法”有不同的公共求和维度：

| 阶段 | 矩阵公式 | 公共求和维度 |
|---|---|---|
| QKᵀ | `[qlen, d] × [d, kvlen] → [qlen, kvlen]` | `d` / `feature` |
| PV | `[qlen, kvlen] × [kvlen, dv] → [qlen, dv]` | `kvlen` / `kv_pos` |

这正是 Self-Attention 中两个核心循环的来源。

---

## 7. 关键辨析：固定一个 head 后，二维只是逻辑视图

为了理解 `QKᵀ`，固定一个 Query head 后可以在数学上写：

```text
Q_query: [qlen, d]
K_kv:    [kvlen, d]
Score:   [qlen, kvlen]

Score = Q_query × K_kvᵀ
```

这个二维视图非常有用：它帮助我们立即确认：

```text
Score[q_pos, kv_pos]
    = Σ_feature Q_query[q_pos, feature]
                × K_kv[kv_pos, feature]
```

因此最内层的累加变量是 `feature`。

但是必须区分两件事：

```text
数学/循环视角：固定 head 后，可将切片理解为二维矩阵。
物理内存视角：原始 Q/K Tensor 仍是三维，stride 并没有改变。
```

## 7.1 Q 的例子

原始 Q：

```text
Q: [qlen, n_head, d]
stride(Q) = [n_head * d, d, 1]
```

固定：

```text
query_head = h
```

在数学上可以写：

```text
Q_query[q_pos, feature]
```

但它实际对应原始三维下标：

```text
Q[q_pos, h, feature]
```

所以正确线性地址是：

```text
q_pos * (n_head * d)
+ h * d
+ feature
```

**不能**因为逻辑视图是 `[qlen, d]` 就错误写成：

```text
q_pos * d + feature
```

后者假设该二维矩阵在物理内存中是连续的 `[qlen, d]`；当前 kernel 没有创建这种副本。

固定 `h` 后，Q 的有效二维 view stride 实际是：

```text
[n_head * d, 1]
```

而不是连续二维数组的：

```text
[d, 1]
```

这表示：一个 token 内部的 `feature` 连续，但从一个 `q_pos` 跳到下一个 `q_pos` 时，必须跨越所有 `n_head` 的数据。

## 7.2 K 的例子

原始 K：

```text
K: [kvlen, n_kv_head, d]
stride(K) = [n_kv_head * d, d, 1]
```

固定：

```text
kv_head = g
```

数学视图：

```text
K_kv[kv_pos, feature]
```

真实物理地址仍是：

```text
K[kv_pos, g, feature]

= kv_pos * (n_kv_head * d)
+ g * d
+ feature
```

同样不能写成：

```text
kv_pos * d + feature
```

除非 `n_kv_head == 1`，或者先复制出一个连续二维数组。

## 7.3 可复用结论

```text
固定一个维度
    ≠ 原始 Tensor 自动改变 shape
    ≠ 原始 Tensor 自动变成连续的新 view
    ≠ 可以丢掉该维度原本对 stride 的影响

固定一个维度
    = 该维度成为固定的基址偏移
    = 数学上只枚举剩余维度
    = 寻址仍使用原始 Tensor 的 shape/stride
```

这是批量矩阵乘法、多头注意力、分组卷积以及带 batch/head 维度的绝大多数 kernel 都需要遵守的原则。

---

## 8. Self-Attention 第一阶段：`QKᵀ`

当前 Tensor 的多维元素是：

```text
Q[q_pos, query_head, feature]
K[kv_pos, kv_head, feature]
```

对 GQA，先确定 KV head：

```cpp
const size_t members = n_head / n_kv_head;
const size_t kv_head = query_head / members;
```

数学公式：

```text
Score[q_pos, kv_pos]
    = scale × Σ_feature
        Q[q_pos, query_head, feature]
        × K[kv_pos, kv_head, feature]
```

写循环前，先把每个元素地址推导出来：

```text
Q[q_pos, query_head, feature]
= q_pos * n_head * d
+ query_head * d
+ feature

K[kv_pos, kv_head, feature]
= kv_pos * n_kv_head * d
+ kv_head * d
+ feature
```

于是 kernel 的核心形式为：

```cpp
for (size_t query_head = 0; query_head < n_head; ++query_head) {
    const size_t kv_head = query_head / members;

    for (size_t q_pos = 0; q_pos < qlen; ++q_pos) {
        for (size_t kv_pos = 0; kv_pos < visible_kv; ++kv_pos) {
            float score = 0.0f;

            for (size_t feature = 0; feature < d; ++feature) {
                score += q[q_pos * n_head * d
                           + query_head * d
                           + feature]
                       * k[kv_pos * n_kv_head * d
                           + kv_head * d
                           + feature];
            }

            score *= scale;
            attention[q_pos * kvlen + kv_pos] = score;
        }
    }
}
```

这里 `Kᵀ` 的含义仍然只是数学上的逻辑转置：数学中把 K 看作 `[d, kvlen]`，物理读取中仍用原始的：

```text
K[kv_pos, kv_head, feature]
```

没有创建转置副本。

---

## 9. Self-Attention 第二阶段：`P × V`

Softmax 后：

```text
P: [qlen, kvlen]
```

固定 Query/KV head 后，在数学上：

```text
V_kv: [kvlen, dv]
Output: [qlen, dv]

Output = P × V_kv
```

公式：

```text
O[q_pos, query_head, value_feature]
    = Σ_kv_pos
        P[q_pos, kv_pos]
        × V[kv_pos, kv_head, value_feature]
```

这里公共求和维度变成：

```text
kv_pos
```

而非第一阶段的 `feature`。

寻址：

```text
P[q_pos, kv_pos]
= attention[q_pos * kvlen + kv_pos]

V[kv_pos, kv_head, value_feature]
= kv_pos * n_kv_head * dv
+ kv_head * dv
+ value_feature

O[q_pos, query_head, value_feature]
= q_pos * n_head * dv
+ query_head * dv
+ value_feature
```

对应循环：

```cpp
for (size_t q_pos = 0; q_pos < qlen; ++q_pos) {
    for (size_t value_feature = 0;
         value_feature < dv;
         ++value_feature) {

        float sum = 0.0f;

        for (size_t kv_pos = 0; kv_pos < kvlen; ++kv_pos) {
            sum += attention[q_pos * kvlen + kv_pos]
                 * v[kv_pos * n_kv_head * dv
                     + kv_head * dv
                     + value_feature];
        }

        out[q_pos * n_head * dv
            + query_head * dv
            + value_feature] = sum;
    }
}
```

---

## 10. 因果 mask 是循环上界的变化

Attention 中的因果 mask 并不需要一定生成一个显式的 mask 矩阵。当前实现通过限制 `kv_pos` 的循环上界实现。

```cpp
const size_t causal_offset = kvlen - qlen;
const size_t visible_kv = causal_offset + q_pos + 1;
```

例如：

```text
kvlen = 10
qlen = 3
causal_offset = 7
```

则：

```text
q_pos = 0：能看 [0, 7]
q_pos = 1：能看 [0, 8]
q_pos = 2：能看 [0, 9]
```

实现为：

```cpp
for (size_t kv_pos = 0; kv_pos < visible_kv; ++kv_pos) {
    // 只计算当前 Query 位置可见的 Score
}
```

这说明另一个通用方法：

> 有些数学约束不是新数组或新计算，而是已有循环的边界、索引映射或分支条件发生变化。

---

## 11. dtype 分发：让内层循环只关心数值计算

当前 CPU 算子的对外接口使用 `std::byte*`，并在入口按 dtype 分发：

```cpp
switch (dtype) {
case LLAISYS_DTYPE_F32:
    return self_attention_(reinterpret_cast<float *>(attn_val), ...);
case LLAISYS_DTYPE_F16:
    return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val), ...);
case LLAISYS_DTYPE_BF16:
    return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val), ...);
default:
    EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
}
```

然后进入：

```cpp
template <typename T>
void self_attention_(T *out, const T *q, const T *k, const T *v, ...)
```

这样做的分工是：

```text
外层 dispatch：解决“运行时数据类型是什么”。
内层模板 kernel：解决“已知 T 后，如何正确地做循环、寻址和计算”。
```

因此内层不需要反复判断 dtype，只需要在计算时把低精度值转换为 `float` 累加，再转换回 `T`：

```cpp
float x = llaisys::utils::cast<float>(input[index]);
output[index] = llaisys::utils::cast<T>(sum);
```

---

## 12. 写完后如何检查索引是否正确

每一个数组访问表达式都应能反向还原成明确的多维下标。

例如：

```cpp
q[q_pos * n_head * d
  + query_head * d
  + feature]
```

应立即读成：

```text
Q[q_pos, query_head, feature]
```

而：

```cpp
k[kv_pos * n_kv_head * d
  + kv_head * d
  + feature]
```

应立即读成：

```text
K[kv_pos, kv_head, feature]
```

若一个地址表达式无法反推回唯一、合理的多维下标，应停下来重新检查：

- 是否漏乘了后续维度的大小；
- 是否把某一维当成了另一维；
- 是否把逻辑转置当作物理转置；
- 固定 head 后是否错误地把三维 stride 当成连续二维 stride；
- 是否遗漏了 batch、head、group、cache offset 等额外维度。

---

## 13. 最终检查清单

实现矩阵/张量 kernel 前后，逐项核对：

```text
[ ] 每个 Tensor 的 shape 是否写清楚？
[ ] 每个维度是否有语义名称？
[ ] 输出元素的数学公式是否写清楚？
[ ] 公共求和维度是否正确？
[ ] 每个数组的原始 stride 是否正确？
[ ] 每个线性地址是否能还原为多维下标？
[ ] 转置是否只是逻辑转置，是否不需要复制？
[ ] 固定维度后，是否仍保留原始 Tensor 的 stride？
[ ] 是否考虑了 GQA head 映射、mask、cache offset 等规则？
[ ] 内层循环是否只做必要的计算，而不是重复做 dtype/shape 判断？
```

---

## 14. 总结

矩阵 kernel 的实现过程不是“先想三层循环，再试着填下标”，而是：

```text
shape
  → 多维元素下标
    → 数学公式
      → 公共求和维度
        → stride
          → 线性 offset
            → 循环
              → C++ 指针代码
```

`linear` 展示了最基础的矩阵乘法和“逻辑转置、不复制数据”的方法；`self_attention` 则在其上增加了 head、GQA 映射、KV cache、causal mask，以及“二维数学视图与三维物理 stride 必须分开理解”的要求。

只要始终先在纸面上写清：

```text
我正在访问哪个 Tensor 的哪个多维元素？
```

再将该多维下标按原始 shape/stride 展开，CPU kernel 中的大多数指针寻址问题都可以被系统地解决。
