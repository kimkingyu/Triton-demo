"""第一步：一维向量加法，显式处理尾部掩码。

学习参考：https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
这是教学实现，不是已有性能优化成果。
"""

import torch
import triton
import triton.language as tl

from ._validation import check_pair, check_tile


@triton.jit
def _vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor, block_size: int = 256) -> torch.Tensor:
    """两个同 dtype、同形状的一维连续 CUDA 张量相加。"""
    check_pair(x, y)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("vector_add requires one-dimensional tensors")
    if x.shape != y.shape:
        raise ValueError("vector_add requires equal shapes")
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("vector_add currently requires contiguous tensors")
    check_tile(block_size, "block_size", 32, 4096)
    out = torch.empty_like(x)
    if x.numel() == 0:
        return out
    with torch.cuda.device(x.device):
        _vector_add_kernel[(triton.cdiv(x.numel(), block_size),)](
            x, y, out, x.numel(), BLOCK=block_size
        )
    return out
