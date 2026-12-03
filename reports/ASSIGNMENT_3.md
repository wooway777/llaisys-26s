# 作业 #3：Qwen2 大模型推理复现报告

## 实现范围

实现 C/C++ Qwen2 后端、C API、ctypes 包装和 Python 权重装载。后端加载 safetensors 中 339 个权重，完成 embedding、attention、MLP、RMSNorm、RoPE、argmax，并使用逐层动态扩容 KV cache。Python 层不使用 PyTorch 实现 LLAISYS 推理逻辑。

## 模型

- `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- 本地目录：`models/DeepSeek-R1-Distill-Qwen-1.5B`
- 下载时如 Xet 无进展，可设置 `HF_HUB_DISABLE_XET=1` 后重试普通 HTTP。

## 复现流程

```bash
xmake f -c --nv-gpu=n -m release -y
xmake -r -y
xmake install -y
.venv/bin/python test/test_infer.py \
  --model /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
  --device cpu --test
```

## 复现结果

- 2026-08-12 官方默认 `--test` 完整贪心对照通过，进程退出码为 0。
- 输入 token：`[151646,151644,15191,525,498,30,151645,151648,198]`。
- Hugging Face 与 LLAISYS 前两步均生成 `[91786,0]`，完整 token 列表逐项相等。
- LLAISYS 成功加载 339 个权重；完整生成因 EOS 提前结束，Hugging Face 耗时 14.62 秒，LLAISYS CPU 耗时 240.20 秒。
- 最终生成文本与完整 token 列表逐项相等；测试输出 `Test passed!`。

## 平台状态

| 平台 | 支持状态 | 验证状态 |
| --- | --- | --- |
| Linux CPU | 完整 Qwen2 + KV cache | 本机官方默认 `--test` 完整验收通过 |
| Windows CPU | 代码支持 | GitHub Actions 覆盖；本机未复验 |
| NVIDIA CUDA | 完整 Qwen2 + KV cache | CUDA 构建通过；本机模型全量验证见作业 #4 |
| 天数 CoreX | 复用 CUDA-compatible 模型路径 | 参考平台加载 339 权重并跨 16-token cache 边界生成通过；本机无硬件 |
