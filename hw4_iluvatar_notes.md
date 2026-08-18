# Iluvatar 智铠100 / MR-V100 适配核心问题记录

> 本文记录把 LLAISYS 的 ivcore 后端从「转调 nvidia 内核」改成「8 个算子独立实现」过程中，在真机上碰到并解决的核心问题。结论一句话：**CoreX SDK 与 CUDA 源码兼容，但硬件行为与 NVIDIA 差异很大，必须真机实测，不能照搬 CUDA 直觉。**

## 0. 环境与工具

| 项 | 值 |
|---|---|
| 硬件 | Iluvatar MR-V100 ×1，compute capability 7.1 |
| 关键参数 | **warpSize = 64**，16 SM，每 SM 最大线程 8192，共享内存 128KB/block，32GB 显存 |
| 软件 | IX-ML / Driver 4.4.0，CUDA Runtime 10.2，CoreX SDK 4.4.0（`/usr/local/corex`），torch 2.7.1 |
| 编译 | CoreX 自带 `clang -x ivcore --cuda-path=/usr/local/corex`（默认目标 arch **ivcore11**） |

真机摸排三件套：

```bash
export LD_LIBRARY_PATH=/usr/local/corex/lib64   # ixsmi、torch 都要它
/usr/local/corex/bin/ixsmi                        # 看设备 / 显存 / 进程
cudaGetDeviceProperties(...)                      # 拿 compute capability、warpSize 等
```

反汇编设备侧 LLVM IR 定位代码生成问题（CoreX 的 `.nv_fatbin` 里是 LLVM IR 而非 PTX）：

```bash
clang -x ivcore --cuda-path=/usr/local/corex -O2 -c foo.cu -o foo.o
export PATH=/usr/local/corex/bin:$PATH            # ixobjdump 内部要调 llvm-dis
ixobjdump --IR foo.o                              # 看设备内核 IR
```

---

## 1. 平台硬件特性（反直觉，决定全部内核设计）

### 1.1 没有 64/128-bit 向量化内存指令 ⭐

**现象**：`float4` / `uint4` / `float2` 全部被 ivcore11 后端拆成一个个 32-bit 访问。IR 实证（16 字节 chunk 被拆成 4 个 `load float`，对齐 16/4/8/4）：

```llvm
%32 = getelementptr i8, ptr addrspace(1) %1, i64 %31   ; 对齐 16
%37 = load float, ptr addrspace(1) %32, align 16
%38 = load float, ptr addrspace(1) %33, align 4        ; +4
%39 = load float, ptr addrspace(1) %34, align 8        ; +8
%40 = load float, ptr addrspace(1) %35, align 4        ; +12
```

**影响**：第一版按 CUDA 直觉写「每线程处理 16 字节块 + 128-bit 向量化」，bf16 add 反而**慢了 14×**（0.061ms → 0.85ms）。原因：向量类型被拆成 4 次 4 字节访问后，warp 内每个线程访问 16 字节连续块 → 单次内存事务利用率只有 25%，合并被破坏。

**解法**：元素级算子一律「每线程一个元素、warp 内地址连续」的完美合并访问 + grid-stride 循环，并把 dtype 分支提出内层循环（编译期消除，不再逐元素判类型）。修正后 add 恢复带宽瓶颈水平（约 350–480 GB/s）。

### 1.2 warpSize = 64

不是 NVIDIA 的 32。块大小取 64 的倍数（`kBlock = 512` = 8 warp），64/128-bit 线程网格排布按 64 对齐。

### 1.3 只有 I8 MMA，无 fp32 MMA（ivcore11）

`mma.h` 里 `F32M16N16K8` 只在 `__ivcore20__` 及以上才有；MR-V100 默认 arch 是 **ivcore11**，只有 `I8M16N16K16`。所以 fp32/f16/bf16 的 linear 不能用 MMA，手写**分块 GEMM**（64×64 输出块 + 16×16 线程 + 每线程 4×4 寄存器分块 + 共享内存缓存 k=16），把朴素逐输出点积从 724ms 压到 18.6ms（**38.9×**）。

---

## 2. 设备侧致命坑

### 2.1 `atomicCAS(unsigned long long)` 使内核挂死 ⭐

**现象**：argmax 第一版用「单调化 float + index 打包成 64-bit key + `atomicMax`」做全局归并。最小探针（512 线程只做 ULL CAS）就直接挂死 GPU，`cudaDeviceSynchronize` 永不返回。

**排查**：`atomicMax(unsigned long long)` 在 CoreX 默认头里根本没暴露（只有 int/uint 重载），用 `atomicCAS` 自旋自实现 → 还是挂。写最小原子探针定位到**是 64-bit 原子本身挂**，不是代码逻辑。

**解法**：放弃全局原子，argmax 改**两阶段无原子归约**：

```
阶段1：每块扫一段，块内共享内存归约 → 写 (单调化最大值, 下标) 到临时缓冲
阶段2：单块归约所有部分结果，解码写 (max_idx, max_val)
```

并列时「值相等取最小下标」（与 CPU/torch 一致），比较逻辑：`值大者胜 || (值相等 && 下标小者胜)`。

### 2.2 `__device__` 全局变量 + `cudaGetSymbolAddress` 在 .so 里的风险

argmax 最初用 `__device__` 全局作归并单元，host 侧 `cudaGetSymbolAddress` 取地址。在共享库 + `-fPIC` 下解析不可靠，一旦取到坏指针，`cudaMemset` 写坏地址 → 上下文被破坏，**后续所有调用（包括之前正常的 add）全部挂起**。

**解法**：内核不用设备全局，scratch 缓冲作为内核参数传入；host 侧用函数内 `static` 指针 + `cudaMalloc` 一次性分配复用，规避符号解析。

---

## 3. 编译 / 链接

| 问题 | 解决 |
|---|---|
| `-x ivcore` 同时编 host+device，`-S -o x.s` 报"cannot specify -o when generating multiple output files" | 先 `-c` 出 `.o`，再用 `ixobjdump --IR` / `llvm-objdump` 分析设备代码 |
| CoreX clang 链接 C++ 报 `_Znam` 未定义（`operator new[]`） | 链接加 `-lstdc++`（build 脚本用 g++ 链接所以没踩到） |
| `esize()` 只标 `__device__`，host 端 `add()` 里调用报 no matching function | 改成 `__host__ __device__ __forceinline__`，host/device 通用 |
| 原 `build_iluvatar.sh` 还编 `src/ops/*/nvidia/*.cu`、注释写着"复用 nvidia 内核" | ivcore 已独立：只编 `src/device/ivcore/*.cu src/ops/*/ivcore/*.cu`，注释同步更新（.so 605KB→490KB） |

---

## 4. 性能测量陷阱

### 4.1 GPU 冷启动时钟噪声会骗人 ⭐

**现象**：python `--profile` 冷启动测旧 add f32 是 0.914ms，以为新内核优化了 10×；充分预热后旧内核其实也是 0.068ms —— 0.9ms 是 GPU 空闲后降频、首个测量被拉满。

**解法**：性能对比用独立 C++ 基准，`cudaEvent` 计时 + 充分 warmup（30 次）+ 多次取均值，避免 python 层 `time.time()` 和冷时钟干扰。同口径下旧/新对比才可信。

### 4.2 挂死内核会弄脏 GPU，连简单 add 都跟着卡

argmax 挂死 → 同一个 bash 循环里后续 add/argmax 全卡（新进程新上下文也卡，因为 GPU 上还有未回收的挂死任务）。`pkill` 掉挂死的 python 后 GPU 自动恢复。排查时先在**独立最小程序**里隔离，别把 python 测试循环当黑盒。

---

## 5. 端到端验证

### 5.1 HF 不可达、机器上没有现成 Qwen2 模型

`test_infer.py` 需要真实 HF checkpoint（config.json + safetensors）+ HF 参照模型，本机 HF 连接被 reset、`/mnt` 只有 Qwen3 系列。

**解法**：用**最小随机权重 checkpoint**（hs=128 / 2 层 / 8 头 / kv 2 / vocab 64 / bf16，权重形状与 C++ `Qwen2::Qwen2` 分配逐一对齐）在 ivcore 上跑通 `generate` 贪心 10 token。这条路径真实覆盖全部 8 个内核 + KV cache 扩容/拷贝（H2D/D2D/D2H），补上了之前唯一没在真机验证的环节。

---

## 6. 操作层面的小坑

- `pkill -f "test/ops"` 会匹配到 `ssh 'bash -c ...test/ops...'` 自身命令行，把自己杀掉 → 进程匹配用更精确的模式或避开 ssh 命令行。
- `tar --exclude='build*'` 会把 `build_iluvatar.sh` 一起排除 → 排除用精确名 `build-ivcore` / `build/`。
- 新建目录 `src/ops/ivcore/`（公共头）和算子目录里的 `ivcore_common.hpp` 不在 xmake 的 `src/ops/*/cpu/*.cpp` / `src/ops/*/nvidia/*.cu` glob 内，CPU/NVIDIA 构建不会编到它们，CI（只跑 CPU）不受影响 —— 改后端别忘核对构建 glob。

---

## 附：最终性能（与旧 nvidia 内核同口径，GPU event + 充分预热）

| 算子（shape） | 旧 | 新 | 提升 |
|---|---|---|---|
| linear（512×4096×4096） | 724ms（朴素逐输出点积） | 18.6ms（分块 GEMM） | **38.9×** |
| argmax（152,064 元素） | 0.064ms（单 block） | 0.041ms（两阶段） | **1.55×** |
| add / swiglu / rms_norm / rope / embedding | 带宽受限 | 持平 | ≈1× |
| self_attention（64×32 头×128 维） | 5.1ms | 5.6ms | ≈1× |
