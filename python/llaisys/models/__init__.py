"""
models子包重导出层
对外屏蔽内部实现文件，外部统一 from llaisys.models import Qwen2
内部可重构 qwen2.py，只要此处导出不变，上层调用不受影响
"""
from .qwen2 import Qwen2
