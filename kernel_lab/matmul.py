"""第三步：基础分块矩阵乘，FP16/BF16 输入、FP32 累加。

学习参考：https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
范围：二维矩阵乘，支持非整齐 M/N/K 和输入 stride；不做自动调优。
"""

import torch
import triton
import triton.language as tl

from ._validation import check_pair, check_tile


@triton.jit
def _matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    m, n, k,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, BLOCK_K)
    a_offsets = rows[:, None] * stride_am + reduction[None, :] * stride_ak
    b_offsets = reduction[:, None] * stride_bk + cols[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for block_index in range(tl.cdiv(k, BLOCK_K)):
        valid_k = reduction + block_index * BLOCK_K < k
        a = tl.load(
            a_ptr + a_offsets,
            mask=(rows[:, None] < m) & valid_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + b_offsets,
            mask=valid_k[:, None] & (cols[None, :] < n),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
        a_offsets += BLOCK_K * stride_ak
        b_offsets += BLOCK_K * stride_bk

    out_offsets = rows[:, None] * stride_cm + cols[None, :] * stride_cn
    tl.store(
        c_ptr + out_offsets,
        acc.to(c_ptr.dtype.element_ty),
        mask=(rows[:, None] < m) & (cols[None, :] < n),
    )


def matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    block_m: int = 32,
    block_n: int = 32,
    block_k: int = 32,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """基础 A[M,K] @ B[K,N]；返回与输入相同 dtype 的 CUDA 张量。"""
    check_pair(a, b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul requires two-dimensional tensors")
    if a.shape[1] != b.shape[0]:
        raise ValueError("matmul inner dimensions must match")
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("matmul currently supports float16 and bfloat16")
    for name, value in (("block_m", block_m), ("block_n", block_n), ("block_k", block_k)):
        check_tile(value, name, 16, 128)
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8 in this experiment")
    if num_stages not in (1, 2, 3):
        raise ValueError("num_stages must be 1, 2, or 3 in this experiment")
    m, k = a.shape
    _, n = b.shape
    if k == 0:
        return torch.zeros((m, n), device=a.device, dtype=a.dtype)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    if m == 0 or n == 0:
        return out
    with torch.cuda.device(a.device):
        _matmul_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
            a, b, out, m, n, k,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            num_warps=num_warps, num_stages=num_stages,
        )
    return out
