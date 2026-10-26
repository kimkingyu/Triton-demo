"""供 ncu 过滤并采集一次向量核函数；只检查计数器通路，不测性能收益。"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from kernel_lab import vector_add


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A real CUDA GPU is required")
    x = torch.arange(8192, device="cuda", dtype=torch.float32)
    y = torch.full_like(x, 2.0)
    output = vector_add(x, y)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, x + y, rtol=0, atol=0)
    print(json.dumps({"scope": "single-kernel counter-access smoke, not a latency benchmark", "N": x.numel(), "correctness_passed": True}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
