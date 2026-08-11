# LLAISYS 实现报告
## Task 0: 入门

编译、安装、运行测试并下载模型:
```sh
git clone https://github.com/synthale/llaisys-26s
xmake build && xmake install
pip install ./python
python3 test/test_runtime.py --device cpu
pip install modelscope
modelscope download --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local_dir ./model
```

## Task 1: 张量
完成测试
```sh
xmake build && xmake install
python3 test/test_tensor.py --device cpu
```

## Task 2: 算子
完成测试
```sh
xmake build && xmake install
python3 test/ops/add.py --device cpu
python3 test/ops/argmax.py --device cpu
python3 test/ops/embedding.py --device cpu
python3 test/ops/linear.py --device cpu
python3 test/ops/rms_norm.py --device cpu
python3 test/ops/rope.py --device cpu
python3 test/ops/self_attention.py --device cpu
python3 test/ops/swiglu.py --device cpu
```

## Task 3: 大语言模型推理
完成测试
```sh
xmake build && xmake install
python3 test/test_infer.py --model ./model --test --device cpu
```

## Task 4：集成 CUDA 并适配两款 CUDA / 类 CUDA 平台

实现平台：沐曦、天数

实验实例配置：
- 沐曦: 曦云 MetaX C500, 16GB
- 天数: 智铠 Iluvatar MR-V100, 32 GB

### 验证步骤

#### 克隆仓库并完成构建：
```sh
sudo apt install xmake
git clone https://github.com/synthale/llaisys-26s
pip install ./python
```
- 沐曦：
```sh
xmake f --root --metax-gpu=y -m release -y
xmake build --root -j 16
xmake install --root -y
```

- 天数：
```sh
CUDA_PATH=/usr/local/corex xmake f --root --nv-gpu=y \
  --cuda=/usr/local/corex -m release -y
CUDA_PATH=/usr/local/corex xmake build --root -j 16
CUDA_PATH=/usr/local/corex xmake install --root -y
```

#### Runtime & 算子测试
- 沐曦：
```sh
/opt/conda/bin/python test/test_runtime.py --device nvidia
/opt/conda/bin/python test/ops/add.py --device nvidia
/opt/conda/bin/python test/ops/argmax.py --device nvidia
/opt/conda/bin/python test/ops/embedding.py --device nvidia
/opt/conda/bin/python test/ops/linear.py --device nvidia
/opt/conda/bin/python test/ops/rms_norm.py --device nvidia
/opt/conda/bin/python test/ops/rope.py --device nvidia
/opt/conda/bin/python test/ops/self_attention.py --device nvidia
/opt/conda/bin/python test/ops/swiglu.py --device nvidia
```

- 天数：
```sh
export PYTHONPATH=./python
export LD_LIBRARY_PATH=/usr/local/corex/lib64
/usr/bin/python3 test/test_runtime.py --device nvidia
/usr/bin/python3 test/ops/add.py --device nvidia
/usr/bin/python3 test/ops/argmax.py --device nvidia
/usr/bin/python3 test/ops/embedding.py --device nvidia
/usr/bin/python3 test/ops/linear.py --device nvidia
/usr/bin/python3 test/ops/rms_norm.py --device nvidia
/usr/bin/python3 test/ops/rope.py --device nvidia
/usr/bin/python3 test/ops/self_attention.py --device nvidia
/usr/bin/python3 test/ops/swiglu.py --device nvidia
```

#### Infer 测试
- 沐曦：
```sh
MACA_PATH=/opt/maca /opt/conda/bin/python test/test_infer.py \
  --model ./model --test --device nvidia --max_steps 4
```
- 天数：
```sh
PYTHONPATH=./python LD_LIBRARY_PATH=/usr/local/corex/lib64 \
  /usr/bin/python3 test/test_infer.py \
  --model ./model --test --device nvidia --max_steps 4
```

### 实测结果
- 在两个平台上均构建通过 C++
- Runtime、GPU 算子和 Qwen2 端到端推理全部通过

## 补充说明
- Self-Attention 当前使用 F32 作为临时 score buffer
- CPU 端的算子没有实现多线程优化，在多核 CPU 上利用率较低，导致较长的测试时长
- 修改了 `src/utils/types.cpp` 中 `_f32_to_f16` 的实现 ([Commit c8238b1](https://github.com/synthale/llaisys-26s/commit/c8238b16ba137a97e55e1537dc14d18a28117fd5))
- MetaX SDK 路径按当前曦云环境使用 `/opt/maca`
