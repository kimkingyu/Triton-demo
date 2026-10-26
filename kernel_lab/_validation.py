"""仅支持本实验明确验证的输入，不默默回退到 CPU。"""

import torch


SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def check_cuda_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be on a CUDA GPU")
    if tensor.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"{name} has unsupported dtype: {tensor.dtype}")


def check_pair(a: torch.Tensor, b: torch.Tensor) -> None:
    check_cuda_tensor(a, "a")
    check_cuda_tensor(b, "b")
    if a.device != b.device:
        raise ValueError("a and b must be on the same CUDA device")
    if a.dtype != b.dtype:
        raise TypeError("a and b must have the same dtype")


def check_tile(value: int, name: str, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not minimum <= value <= maximum or value & (value - 1):
        raise ValueError(f"{name} must be a power of two in [{minimum}, {maximum}]")
