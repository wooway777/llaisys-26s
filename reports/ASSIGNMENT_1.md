# 作业 #1：张量复现报告

## 实现范围

实现 `Tensor::load`、`isContiguous`、`view`、`permute`、`slice`，并补全模型推理所需的 `contiguous`、`reshape` 和 `to`。视图操作共享 storage，不复制数据；切片正确计算字节 offset；`view` 会拒绝 stride 不兼容的形状。

## 复现环境

- WSL2 Ubuntu 26.04，x86_64
- GCC 15.2.0，Xmake 3.0.7
- Python 3.14.4，PyTorch 2.13.0+cpu
- 仓库基线：`7740d46`

## 复现流程

```bash
cd /root/workspace/llaisys-26s
xmake f -c --nv-gpu=n -m release -y
xmake -r -y
xmake install -y
python3 -m venv .venv
.venv/bin/pip install ./python
.venv/bin/python test/test_tensor.py
```

## 复现结果

2026-08-12 本机 WSL clean release build 通过；`test/test_tensor.py` 退出码为 0，load、view、permute、slice 的 shape、stride 与数据均和 PyTorch 一致。

## 平台状态

| 平台 | 支持状态 | 验证状态 |
| --- | --- | --- |
| Linux CPU | 支持 | 本机 WSL 实测通过 |
| Windows CPU | 支持 | 源仓库 GitHub Actions 覆盖；本机未复验 |
| NVIDIA CUDA | 支持 | RTX 3060 Runtime/算子路径实测通过 |
| 天数 CoreX | 支持 CUDA-compatible 路径 | 本机无硬件；参考 BI-V150/CoreX 4.4 实机通过 |

