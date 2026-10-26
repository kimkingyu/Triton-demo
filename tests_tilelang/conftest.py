"""显式选择的双后端 GPU 套件；缺依赖/设备必须失败而不是跳过。"""

import importlib.util

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def require_dual_backend_environment():
    for package in ("triton", "tilelang"):
        if importlib.util.find_spec(package) is None:
            pytest.fail(f"required backend {package} is missing; use KERNEL_LAB_PYTHON for the experiment environment")
    if not torch.cuda.is_available():
        pytest.fail("the dual-backend suite requires a real CUDA GPU")
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    yield
    torch.cuda.synchronize()
