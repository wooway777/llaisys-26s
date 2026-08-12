# 作业 #2：CPU 算子复现报告

## 实现范围

实现 argmax、embedding、linear、rms_norm、rope、self_attention、swiglu 的 CPU 后端，覆盖 Float32、Float16、BFloat16。Self-attention 支持 causal mask、GQA 和已有 KV cache；linear 支持可选 bias 与 K=0；计算累加使用 FP32 以控制低精度误差。

## 复现流程

完成 CPU release build/install 后运行：

```bash
for op in add argmax embedding linear rms_norm rope self_attention swiglu; do
    .venv/bin/python "test/ops/${op}.py" --device cpu
done
```

## 复现结果

2026-08-12 本机 WSL 全部 8 个脚本退出码为 0，三种浮点类型全部通过。额外覆盖：

- linear：有/无 bias、K=0、FP16 cancellation 结果 7008；
- RMSNorm：65,536 行；
- self_attention：GQA、value/head dim 257、KV length 32,769；
- 大形状 linear `(512,4096) x (4096,4096)`。

## 平台状态

| 平台 | 支持状态 | 验证状态 |
| --- | --- | --- |
| Linux CPU | 8 算子、三精度 | 本机官方测试实测通过 |
| Windows CPU | 8 算子、三精度 | GitHub Actions 构建矩阵覆盖；本机未复验 |
| NVIDIA CUDA | 8 算子、三精度 | RTX 3060 NumPy 独立参考测试通过 |
| 天数 CoreX | 复用 CUDA-compatible kernels | 本机无硬件；参考 BI-V150/CoreX 4.4 实机通过 |

