from typing import Sequence
from ..libllaisys import LIB_LLAISYS   # 导入底层C导出库对象，是ctypes包装的C/C++动态库
from ..libllaisys import DeviceType   

from pathlib import Path
import safetensors
import torch
import json
from ctypes import byref, c_int64      # ctypes：Python调用C动态库工具

from ..libllaisys.models.qwen2 import LlaisysQwen2Meta  # ctypes包装的C端Qwen2模型元信息结构体

# safetensors 读出的 torch dtype → llaisys DataType 枚举值
_TORCH_DTYPE_TO_LLAISYS = {
    torch.bfloat16: 19,  
    torch.float16: 12,   
    torch.float32: 13,  
}


class Qwen2:
    """
    Python封装的Qwen2模型包装类
    职责：读取HF模型配置、读取safetensors权重、调用底层C库完成模型创建、权重加载、推理生成
    """
    def __init__(self,model_path,device: DeviceType = DeviceType.CPU, cache_len: int = 4096):
        #param cache_len: KV‑Cache最大序列长度，上下文窗口上限
        model_path = Path(model_path)

        with open(model_path / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        # 优先读config里head_dim，没有就 hidden_size / num_attention_heads
        head_dim = cfg.get("head_dim") or (cfg["hidden_size"] // cfg["num_attention_heads"])

        # 由字符串反射得到torch.dtype 对象
        torch_dtype = getattr(torch, cfg.get("torch_dtype", "bfloat16"), torch.bfloat16)

        meta = LlaisysQwen2Meta()
        meta.dtype = _TORCH_DTYPE_TO_LLAISYS.get(torch_dtype, 19) # 映射到底层库数据类型编码，取不到默认bf16(19)
        meta.nlayer = cfg["num_hidden_layers"]       # transformer层数
        meta.hs = cfg["hidden_size"]                 # hidden_size，隐藏层维度
        meta.nh = cfg["num_attention_heads"]         # query头总数量
        meta.nkvh = cfg["num_key_value_heads"]        # KV头数量(GQA/MQA)
        meta.dh = head_dim                           # 单头维度
        meta.di = cfg["intermediate_size"]           # FFN中间层维度
        meta.maxseq = cache_len                      # KV cache最大序列长度
        meta.voc = cfg["vocab_size"]                 # 词表大小
        meta.epsilon = float(cfg.get("rms_norm_eps", 1e-6)) # RMS Norm的epsilon
        meta.theta = float(cfg.get("rope_theta", 10000.0)) # RoPE旋转位置编码theta参数
        meta.end_token = int(cfg.get("eos_token_id", 0))   # EOS结束token id

        # 【调用C库】创建Qwen2模型实例
        # byref：取C结构体指针；
        self._model = LIB_LLAISYS.llaisysQwen2ModelCreate(byref(meta), int(device), None, 0)
        self._cache_len = cache_len      # 保存KV cache上限
        self._end_token = int(meta.end_token) # 保存eos id

        # sorted保证加载顺序稳定
        for file in sorted(model_path.glob("*.safetensors")):
            data_ = safetensors.safe_open(str(file), framework="pt", device="cpu")
            # 迭代这个权重文件内每一个权重的名字
            for name_ in data_.keys():
                tensor = data_.get_tensor(name_).contiguous() # 读取tensor，contiguous()保证内存连续（传给C库必须连续内存）

                # 【调用C库】加载单块权重到底层模型
                # self._model：C模型句柄
                # name_.encode("utf-8")：权重名字转为bytes，C函数接收char*
                # tensor.data_ptr()：tensor底层内存起始指针，直接把torch内存裸指针传给C
                LIB_LLAISYS.llaisysQwen2ModelLoadWeight(
                    self._model,
                    name_.encode("utf-8"),
                    tensor.data_ptr(),
                )


    def __del__(self):
        """
        Python析构魔术方法：对象被垃圾回收时自动调用
        作用：释放C库侧模型资源，防止内存泄漏
        """
        # getattr做安全判断：防止对象初始化失败，_model属性不存在时报错
        if getattr(self, "_model", None) is not None:
            LIB_LLAISYS.llaisysQwen2ModelDestroy(self._model) # C库销毁模型，释放C侧堆内存
            self._model = None

    def reset(self):
        """重置模型状态：清空KV‑Cache，准备新一轮推理"""
        LIB_LLAISYS.llaisysQwen2ModelReset(self._model)

    def generate(
        self,
        inputs: Sequence[int],      # prompt输入token id序列，list可，Sequence兼容序列类型
        max_new_tokens: int = None,  # 最多生成多少个新token
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        """
        文本生成入口
        返回完整token id列表：prompt输入 + 生成输出
        """
        if max_new_tokens is None:
            max_new_tokens = 128

        # 安全校验：prompt长度+待生成长度，不能超过KV‑Cache总容量
        if len(inputs) + max_new_tokens > self._cache_len:
            raise ValueError(
                f"prompt({len(inputs)}) + max_new_tokens({max_new_tokens}) exceeds KV cache "
                f"length {self._cache_len}; re-create Qwen2 with a larger cache_len"
            )

        self.reset() # 推理前重置KV cache状态

        n = len(inputs)
        # ctypes：把python int序列转为C语言 int64数组，传给C推理接口
        # (c_int64 * n)：创建一个 ctypes 数组类型，长度固定为 n，等价于 C 的 int64_t[n]
        # (c_int64 * n)(*inputs)：实例化这个数组；*inputs 把 Python list 拆包，逐个赋值到 C 数组。
        ids = (c_int64 * n)(*inputs)

        # llaisysQwen2ModelInfer：【Prefill阶段】输入完整prompt，做prefill推理，返回第一个预测的next token
        nxt = LIB_LLAISYS.llaisysQwen2ModelInfer(self._model, ids, n)

        out = list(inputs) + [int(nxt)] # 输出序列 = prompt + 第一个生成token
        steps = 1

        # 循环解码：step阶段，单token步进推理，直到遇到eos或者达到最大生成长度
        while nxt != self._end_token and steps < max_new_tokens:
            # llaisysQwen2ModelStep：【Decode阶段】输入上一步token，单步向前推理，返回下一个token
            nxt = LIB_LLAISYS.llaisysQwen2ModelStep(self._model, nxt)
            out.append(int(nxt))
            steps += 1
        return out
