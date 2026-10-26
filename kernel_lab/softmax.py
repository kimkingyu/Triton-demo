"""第二步：逐行融合 Softmax，减最大值后在 FP32 中计算。

学习参考：https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
范围：二维张量、有限输入值、最多 4096 列；不实现 dropout 或反向传播。
"""

import torch
import triton
import triton.language as tl

from ._validation import check_cuda_tensor


@triton.jit
def _softmax_kernel(
    x_ptr,
    out_ptr,
    input_row_stride,
    input_col_stride,
    output_row_stride,
    n_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    offsets = row * input_row_stride + cols * input_col_stride
    values = tl.load(x_ptr + offsets, mask=cols < n_cols, other=-float("inf"))
    values = values.to(tl.float32)
    numerator = tl.exp(values - tl.max(values, axis=0))
    denominator = tl.sum(numerator, axis=0)
    result = numerator / denominator
    tl.store(out_ptr + row * output_row_stride + cols, result, mask=cols < n_cols)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """沿最后一维做 Softmax；接受正步长的非连续输入。"""
    check_cuda_tensor(x, "x")
    if x.ndim != 2:
        raise ValueError("softmax requires a two-dimensional tensor")
    rows, cols = x.shape
    if cols > 4096:
        raise ValueError("this teaching kernel supports at most 4096 columns")
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if rows == 0 or cols == 0:
        return out
    block = triton.next_power_of_2(cols)
    warps = 4 if block <= 2048 else 8
    with torch.cuda.device(x.device):
        _softmax_kernel[(rows,)](
            x, out, x.stride(0), x.stride(1), out.stride(0), cols,
            BLOCK=block, num_warps=warps,
        )
    return out
