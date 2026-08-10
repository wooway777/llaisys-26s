"""
# 包导入说明
# __init__.py 的两个核心作用：
# 1. 将当前文件夹标记为Python包，支持外部import；
# 2. 重导出(Re‑export)：把子模块/子包的类、函数提升到上层命名空间，对外屏蔽内部文件结构。
#
# 示例：models/__init__.py 将 Qwen2 从 qwen2.py 导出到 llaisys.models。
# 本文件 from .models import * 会把models公开符号导入顶层llaisys；
# 语法上可以 from llaisys import Qwen2，但不推荐。
# 规范写法：from llaisys.models import Qwen2，语义清晰，避免顶层命名空间污染。
#
# 注意：test目录脚本能import llaisys，因为pip install -e ./python。
# import * 会导入全部非下划线开头名字，容易发生命名冲突，工程尽量避免。
"""

from .runtime import RuntimeAPI
from .libllaisys import DeviceType
from .libllaisys import DataType
from .libllaisys import MemcpyKind
from .libllaisys import llaisysStream_t as Stream
from .tensor import Tensor
from .ops import Ops
from . import models
from .models import *

__all__ = [
    "RuntimeAPI",
    "DeviceType",
    "DataType",
    "MemcpyKind",
    "Stream",
    "Tensor",
    "Ops",
    "models",
]
