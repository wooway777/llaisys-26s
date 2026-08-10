# 作业四：CUDA 双平台适配报告

## 实现内容

- 实现 CUDA Runtime API：设备切换与同步、流管理、设备/页锁定主机内存、同步与异步拷贝。
- 为 add、argmax、embedding、linear、rms_norm、rope、self_attention、swiglu 增加 CUDA 实现。
- linear 使用 cuBLAS，并兼容 CUDA 10.2 与 CUDA 12 的 `cublasGemmEx` 接口。
- Qwen2 CUDA 推理支持 KV Cache，并在 argmax 后完成必要的流同步和 D2H token 拷贝。
- Xmake 同时支持 NVIDIA nvcc 和天数 CoreX clang `ivcore` 编译流程。
- CoreX 4.4 不提供 `libcudadevrt`，项目仅在 CoreX 上构建一个兼容静态库，解决旧版 Xmake 即使关闭 RDC 仍强制链接该库的问题。
- 修复 self-attention 官方测试中 causal mask 未创建在目标设备上的问题。

## 平台状态

| 平台 | 环境 | 状态 |
| --- | --- | --- |
| NVIDIA | GeForce RTX 4090 D 24 GB；驱动 570.124.06；CUDA 12.8 | Runtime、全部 8 个算子、Qwen2 端到端推理通过 |
| 天数智芯 | Iluvatar BI-V150 32 GB；IX-ML/CoreX 4.4.0；CUDA 兼容层 10.2 | 干净构建、动态链接、Runtime、全部 8 个算子、Qwen2 端到端推理通过 |

项目沿用现有 `LLAISYS_DEVICE_NVIDIA` 枚举表示 CUDA 或类 CUDA 后端；CoreX 通过 CUDA 兼容 API 使用同一套上层调度和算子接口。

## 构建复现

NVIDIA：

```bash
xmake clean -a -y
xmake f -y --nv-gpu=y -m release
xmake -y
xmake install -y
```

天数 CoreX：

```bash
export CUDA_PATH=/usr/local/corex
/root/.local/bin/xmake clean --root -a -y
/root/.local/bin/xmake f --root -y --nv-gpu=y -m release
/root/.local/bin/xmake --root -y
/root/.local/bin/xmake install --root -y
```

在 Xmake 2.8.7 上，清配置与打开项目选项应分成两条命令；把 `-c` 与 `--nv-gpu=y` 放在同一条命令中会清掉刚传入的项目选项。

## 测试复现

```bash
python test/test_runtime.py --device nvidia
python test/test_tensor.py
for op in add argmax embedding linear rms_norm rope self_attention swiglu; do
    python "test/ops/${op}.py" --device nvidia
done
python test/test_infer.py \
    --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
    --device nvidia --max_steps 2 --test
```

## 验证结果

### NVIDIA

- 从空构建目录完成全量编译、device link、共享库链接与安装；`ldd -r` 无未解析符号。
- Runtime、Tensor 与 8 个官方算子脚本全部通过，覆盖 `float32`、`float16`、`bfloat16` 和官方大尺寸。
- 额外 GQA self-attention 形状 `(qlen=3, kvlen=7, nh=6, nkvh=2, hd=16)` 通过。
- DeepSeek-R1-Distill-Qwen-1.5B 两步贪心推理与 PyTorch token 完全一致；PyTorch 约 0.96 秒，LLAISYS 约 0.02 秒。

### 天数 CoreX

- 从空构建目录编译全部 CUDA 源，自动生成 CoreX `libcudadevrt.a` 兼容目标并成功链接；`ldd -r` 无未解析符号。
- 1 MiB H2D、D2D、D2H 同步拷贝以及页锁定内存、异步流拷贝全部通过。
- 8 个算子在 `float32`、`float16`、`bfloat16` 下通过，包含官方大尺寸和额外 GQA attention。
- 官方大尺寸 RoPE `(512, 4, 4096)` 与同卡 CoreX TensorFlow 参考最大绝对误差为 `1.1920929e-7`，低于 `1e-4` 容差。
- 完整尺寸 linear `(512,4096) @ (4096,4096)^T` 三种精度均通过。
- DeepSeek-R1-Distill-Qwen-1.5B 权重上传后经 SHA-256 校验与 NVIDIA 机器完全一致。
- 使用相同的 10 个输入 token 完成两步贪心推理，生成 token `[91786, 0]` 与 NVIDIA/PyTorch 基准完全一致，LLAISYS 约 0.230 秒。
