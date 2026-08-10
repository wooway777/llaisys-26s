# 作业四：CUDA 双平台适配与验证报告

## 提交范围

本分支完成 Assignment #4 要求的两种 CUDA/CUDA-compatible 平台适配：NVIDIA CUDA 与天数智芯 CoreX。由于作业四的 GPU 推理依赖 Tensor、CPU 算子和 Qwen2 模型代码，提交历史同时包含作业一至三的前置实现。

核心 C++/CUDA 修复基线为 537fce0；其后只补充可复现测试和本报告，不改变已验证的后端实现。

## 实现内容

### Runtime 与设备管理

- 实现设备查询、切换与同步，CUDA stream 创建/销毁，设备内存与页锁定主机内存分配/释放，以及同步、异步 H2D/D2D/D2H 拷贝。
- Runtime 在创建 stream 前切换到目标设备；线程本地 Context 持久缓存每个设备的 Runtime，避免重复惰性创建和资源泄漏。
- Python RuntimeAPI.set_device 对负数和越界设备编号抛出 ValueError。
- 零元素 Tensor 与 CPU 零字节分配/拷贝显式短路，覆盖 linear 的 K=0 情况。

### CUDA 算子

- 为 add、argmax、embedding、linear、rms_norm、rope、self_attention、swiglu 实现 CUDA 后端，覆盖 float32、float16、bfloat16。
- linear 使用 cuBLAS。先在输出中以 FP32 累加语义预填 bias，再以 beta=1 执行 GEMM，避免 F16 中间结果先溢出；K=0 时返回广播 bias 或全零。
- self_attention 使用数值稳定的 online softmax，按 key/value 分块处理；动态共享内存固定为 2048 bytes，不再随 KV 长度增长。实现 causal mask、GQA、多 value tile 和超长 KV。
- add、embedding、rope、swiglu、linear bias 使用 64 位 grid-stride 索引；RMSNorm 对被截断的 row grid 做循环并在行间同步。
- 修正 embedding 测试缺失断言，以及 argmax 仅任一输出正确就放行的问题。

### 构建与模型

- Xmake 支持 NVIDIA nvcc 和 CoreX clang/ivcore 两条编译路径，并按 CUDA 版本选择兼容的 cublasGemmEx 参数。
- CoreX 4.4 缺少 libcudadevrt；仅在识别到该环境时生成空兼容静态目标，规避 Xmake 2.8.7 的强制链接行为。
- Qwen2 GPU 推理支持权重加载、KV Cache、CUDA 算子调度，以及 argmax 后 stream 同步和 token D2H 拷贝。

## 验证平台

| 平台 | 环境 | 验证状态 |
| --- | --- | --- |
| NVIDIA | GeForce RTX 4090 D 24 GB；驱动 570.124.06；CUDA 12.8 | clean build、动态链接、Runtime、8 算子三精度、边界回归通过 |
| 天数智芯 | Iluvatar BI-V150 32 GB；IX-ML/CoreX 4.4；CUDA 兼容层 10.2；Xmake 2.8.7 | 隔离目录 clean build、动态链接、Runtime、8 算子三精度、边界回归、Qwen2 推理通过 |

项目沿用 LLAISYS_DEVICE_NVIDIA 枚举表示 CUDA 或 CUDA-compatible 后端；CoreX 通过兼容 API 复用相同的上层调度和算子接口。

## 构建复现

### NVIDIA

~~~bash
xmake clean -a -y
xmake f -y --nv-gpu=y -m release
xmake -r -y
xmake install -y
ldd -r python/llaisys/libllaisys/libllaisys.so
~~~

### 天数 CoreX

~~~bash
export CUDA_PATH=/usr/local/corex
/root/.local/bin/xmake clean --root -a -y
/root/.local/bin/xmake f --root -y --nv-gpu=y -m release
/root/.local/bin/xmake --root -r -y
/root/.local/bin/xmake install --root -y
ldd -r python/llaisys/libllaisys/libllaisys.so
~~~

非 root 用户应去掉 --root。Xmake 2.8.7 中 clean 与配置必须分开执行，否则清理动作会丢弃同一命令传入的 nv-gpu 选项。

### Python 环境

有兼容 PyTorch 的环境可安装完整 Python 包：

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ./python
~~~

CoreX 环境若没有兼容的 PyTorch，可使用仓库内不依赖 PyTorch 的验证脚本：

~~~bash
python -m pip install numpy ml_dtypes safetensors
python -m pip install --no-deps -e ./python
~~~

## 测试复现

### Runtime 与官方测试

~~~bash
python test/test_runtime.py --device nvidia
python test/test_tensor.py
for op in add argmax embedding linear rms_norm rope self_attention swiglu; do
    python "test/ops/${op}.py" --device nvidia
done
~~~

### 无 PyTorch 的跨平台独立验证

~~~bash
python test/test_cuda_numpy.py
~~~

该脚本用 NumPy/ml_dtypes 独立计算参考结果，覆盖 8 个算子的三种浮点类型、K=0 linear、F16 消溢出、65,536 行 RMSNorm、value_dim=257 的 GQA、KV=32,769 的 attention，以及 16,776,961 元素的 capped-grid 第二轮 add。

资源受限时可执行 python test/test_cuda_numpy.py --quick，跳过两个占用内存较大的 grid-stride 边界用例。

### Qwen2 推理

~~~bash
python test/test_infer.py \
    --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
    --device nvidia --max_steps 20 --test
~~~

该命令会同时运行 Hugging Face/PyTorch 参考，需要兼容的 PyTorch 与 transformers。CoreX 最终环境未安装厂商 PyTorch；其模型结果使用相同 safetensors 权重和固定输入 token 直接调用 LLAISYS Qwen2 路径验证，不将该结果表述为官方 test/test_infer.py 在 CoreX 上通过。

## 验证结果

### NVIDIA

- 从空构建目录全量编译、device link、共享库链接和安装通过；ldd -r 无未解析符号。
- CPU 与 NVIDIA Runtime 回归通过：同步/异步 pinned H2D、D2D、D2H，资源释放和非法设备编号均通过。
- 8 个官方 CUDA 算子脚本全部通过，覆盖 float32、float16、bfloat16。
- test/test_cuda_numpy.py 完整通过，包括：
  - attention：KV=32,769 的三种精度、value_dim=257 的 GQA；
  - linear：有/无 bias、K=0，以及 F16 cancellation 精确输出 7008；
  - RMSNorm：65,536 行，实际进入 capped-grid 第二轮；
  - add：16,776,961 元素，实际进入 grid-stride 第二轮。
- 原始 Qwen2 两步贪心结果 [91786, 0] 与 PyTorch 参考一致。

### 天数 CoreX

- 在隔离的干净克隆中编译全部 CUDA 源并安装；ldd -r 无未解析符号，未修改平台上的原工作目录。
- 无 PyTorch Runtime 测试通过 pinned host 的异步 H2D/D2D/D2H 和非法设备编号保护。
- NumPy 独立参考验证中，8 个算子的 float32、float16、bfloat16 全部通过；NVIDIA 小节列出的全部边界用例也通过。
- DeepSeek-R1-Distill-Qwen-1.5B 成功加载 339 个权重。模型 SHA-256：

  58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945

- 相同 10 个输入 token 连续生成 20 个 token，并跨越 16-token KV Cache 容量边界：

  [91786, 0, 358, 2776, 18183, 39350, 10911, 16, 11, 458, 20443, 11229, 17847, 3465, 553, 18183, 39350, 13, 358, 2776]

## 自动化与质量检查

- GitHub Actions 在 Ubuntu 与 Windows 上执行 CPU build/install、Runtime、Tensor、8 算子和 Qwen2 测试；CI 结果以 PR checks 为准。
- GPU 结果来自上述两台实机的人工 clean-build 回归；当前 workflow 没有 GPU runner。
- Python 语法检查和 git diff --check 通过。

## 已知限制

- NVIDIA 与 CoreX 验证机器都只有一张可见 GPU。仓库已加入双 GPU Runtime 切换的条件测试，但本次没有动态实测双卡路径。
- Python set_device 已拦截非法编号；其他原生 C/ctypes 接口仍没有统一的错误状态返回，不能保证所有 C++/CUDA 异常都安全穿越 C ABI。
- 64 位 grid-stride 已用超过单次 capped grid 的真实分配测试覆盖，但没有申请超过 2^32 个元素的显存级测试。
- CoreX 自动识别依赖 /usr/local/corex，libcudadevrt 兼容目标针对 CoreX 4.4 与 Xmake 2.8.7；换版本后需重新确认。
- 当前 GPU 架构使用 native 构建，产物不保证直接复制到不同 GPU 架构运行。
- self_attention 以正确性和低共享内存占用为优先；value_dim 超过 256 时会按 value tile 重算部分 QK，仍有性能优化空间。

## 结论

作业四要求的 CUDA Runtime、8 个 CUDA 算子、GPU 模型推理和两种硬件平台验证均已覆盖。修复后的提交补齐了原版本在长序列、低精度溢出、零维矩阵、多设备资源和大索引上的正确性边界；未实测或环境相关部分已单独列出。
