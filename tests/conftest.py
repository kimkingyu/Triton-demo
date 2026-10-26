"""所有实验共享真实 GPU 要求与一致的数值精度设置。"""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def require_gpu():
    if not torch.cuda.is_available():
        pytest.fail("CUDA GPU is required; run these tests inside the configured WSL2 environment")
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    yield
    torch.cuda.synchronize()
