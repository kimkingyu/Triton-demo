"""FX → 独立 MLIR20 图优化 → Triton GPU 后端的受限推理编译器原型。"""

from .backend import TensorCompilerBackend, make_backend
from .compiler import cache_info, clear_compilation_cache, compile_program
from .contract import CompileError, GuardError, ToolchainError, UnsupportedGraphError

__all__ = ["compile_program", "make_backend", "TensorCompilerBackend", "cache_info", "clear_compilation_cache",
           "CompileError", "GuardError", "ToolchainError", "UnsupportedGraphError"]
