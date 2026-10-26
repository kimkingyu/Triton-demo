"""受限范围的 Triton self-attention 前向教学实现。

从本工程 Online Softmax 数学参考迁移，算法参考官方教程：
https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html

范围：CUDA；同形状 Q/K/V [B,H,N,D]；FP16/BF16；1<=N<=4096；
D 属于 {16,32,64,128}；普通/causal；支持各输入独立的非负 stride。
不支持 dropout、任意额外 mask、GQA、非方形注意力、KV Cache 或反向。
输入应有限，且 QK 分数不溢出 FP32；包装函数不逐次扫描 GPU 元素。
这是前向算子实现，不宣称是完整 FlashAttention-2 或性能优于成熟库。
"""

import math

import torch
import triton
import triton.language as tl

from ._validation import check_cuda_tensor, check_tile


@triton.jit
def _attention_fwd_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_on, stride_od,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    query_start = tl.program_id(0) * BLOCK_Q
    batch_head = tl.program_id(1)
    batch = batch_head // H
    head = batch_head % H
    rows = query_start + tl.arange(0, BLOCK_Q)
    columns = tl.arange(0, BLOCK_K)
    dims = tl.arange(0, D)
    valid_rows = rows < N

    q_base = q_ptr + batch * stride_qb + head * stride_qh
    k_base = k_ptr + batch * stride_kb + head * stride_kh
    v_base = v_ptr + batch * stride_vb + head * stride_vh
    out_base = out_ptr + batch * stride_ob + head * stride_oh
    q = tl.load(
        q_base + rows[:, None] * stride_qn + dims[None, :] * stride_qd,
        mask=valid_rows[:, None], other=0.0,
    )

    m = tl.full((BLOCK_Q,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_Q,), tl.float32)
    acc = tl.zeros((BLOCK_Q, D), tl.float32)
    end_key = N
    if CAUSAL:
        end_key = tl.minimum(query_start + BLOCK_Q, N)

    for key_block in range(tl.cdiv(end_key, BLOCK_K)):
        keys = key_block * BLOCK_K + columns
        valid_keys = keys < N
        # K 按 [D, BLOCK_K] 读取，直接供 Q @ K^T 使用。
        k = tl.load(
            k_base + dims[:, None] * stride_kd + keys[None, :] * stride_kn,
            mask=valid_keys[None, :], other=0.0,
        )
        scores = tl.dot(q, k) * SCALE
        allowed = valid_rows[:, None] & valid_keys[None, :]
        if CAUSAL:
            allowed = allowed & (keys[None, :] <= rows[:, None])
        scores = tl.where(allowed, scores, -float("inf"))

        new_m = tl.maximum(m, tl.max(scores, axis=1))
        # 尾部无效查询行不能做 -inf - (-inf)，显式给它们一个有限基准。
        safe_m = tl.where(valid_rows, new_m, 0.0)
        alpha = tl.exp(m - safe_m)
        probabilities = tl.exp(scores - safe_m[:, None])
        l = alpha * l + tl.sum(probabilities, axis=1)

        v = tl.load(
            v_base + keys[:, None] * stride_vn + dims[None, :] * stride_vd,
            mask=valid_keys[:, None], other=0.0,
        )
        # P 回到输入精度后做 PV；acc/m/l 保持 FP32。这个转换会带来误差。
        acc = acc * alpha[:, None] + tl.dot(probabilities.to(v.dtype), v)
        m = safe_m

    denominator = tl.where(l > 0.0, l, 1.0)
    output = (acc / denominator[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(
        out_base + rows[:, None] * stride_on + dims[None, :] * stride_od,
        output, mask=valid_rows[:, None],
    )


def triton_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    block_q: int = 32,
    block_k: int = 32,
    num_warps: int = 4,
    num_stages: int = 1,
) -> torch.Tensor:
    """在 GPU 上执行一个分块 Attention 前向，返回连续布局的输出。

    此接口只检查元信息，不对元素执行 isfinite().item() 等同步扫描，
    便于后续预热后的 CUDA Graph 测评。非有限/溢出输入不在支持范围。
    """
    for value, name in ((q, "q"), (k, "k"), (v, "v")):
        check_cuda_tensor(value, name)
    if any(x.ndim != 4 for x in (q, k, v)):
        raise ValueError("q, k, v must have shape [B,H,N,D]")
    if not (q.shape == k.shape == v.shape):
        raise ValueError("this kernel requires equal q/k/v shapes")
    if any(dimension == 0 for dimension in q.shape):
        raise ValueError("q, k, v dimensions must be nonempty")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, v must be on the same CUDA device")
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError("q, k, v must have the same dtype")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("this kernel supports only float16 and bfloat16")
    if any(x.requires_grad for x in (q, k, v)):
        raise ValueError("this kernel is forward-only; detach gradient inputs explicitly")
    if any(stride < 0 for x in (q, k, v) for stride in x.stride()):
        raise ValueError("negative strides are not supported")
    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    batch, heads, n, d = q.shape
    if n > 4096:
        raise ValueError("this first version supports sequence lengths up to 4096")
    if d not in (16, 32, 64, 128):
        raise ValueError("head dimension must be 16, 32, 64, or 128")
    check_tile(block_q, "block_q", 16, 64)
    check_tile(block_k, "block_k", 16, 64)
    if isinstance(num_warps, bool) or not isinstance(num_warps, int) or num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    if isinstance(num_stages, bool) or not isinstance(num_stages, int) or num_stages not in (1, 2):
        raise ValueError("num_stages must be 1 or 2")
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    with torch.cuda.device(q.device):
        _attention_fwd_kernel[(triton.cdiv(n, block_q), batch * heads)](
            q, k, v, output,
            *q.stride(), *k.stride(), *v.stride(), *output.stride(),
            N=n, H=heads, D=d, SCALE=1.0 / math.sqrt(d), CAUSAL=causal,
            BLOCK_Q=block_q, BLOCK_K=block_k,
            num_warps=num_warps, num_stages=num_stages,
        )
    return output
