"""Attention 数学参考：完整矩阵与分块 Online Softmax。

本模块全部使用 PyTorch 运算，不是融合 Triton Kernel，也不声称更快。
只支持有限、非空、同形状 Q/K/V [B,H,N,D]；方形 self-attention；
前向推理；无 dropout、额外 mask、GQA、KV Cache 或反向传播。

递推算法参考：
https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
"""

import math

import torch


FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_inputs(q, k, v, causal):
    if not all(isinstance(x, torch.Tensor) for x in (q, k, v)):
        raise TypeError("q, k, v must be torch.Tensor objects")
    if any(x.ndim != 4 for x in (q, k, v)):
        raise ValueError("q, k, v must have shape [B,H,N,D]")
    if not (q.shape == k.shape == v.shape):
        raise ValueError("this self-attention reference requires equal q/k/v shapes")
    if any(dim == 0 for dim in q.shape):
        raise ValueError("q, k, v dimensions must be nonempty")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, v must be on the same device")
    if not (q.dtype == k.dtype == v.dtype) or q.dtype not in FLOAT_DTYPES:
        raise TypeError("q, k, v must have the same supported floating dtype")
    if not isinstance(causal, bool):
        raise TypeError("causal must be a bool")
    if any(x.requires_grad for x in (q, k, v)):
        raise ValueError("this reference is forward-only; detach gradient inputs explicitly")
    if not all(torch.isfinite(x).all().item() for x in (q, k, v)):
        raise ValueError("this reference requires finite q/k/v inputs")


def _validate_block(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _accumulation_dtype(q):
    return torch.float64 if q.dtype == torch.float64 else torch.float32


@torch.no_grad()
def dense_attention(q, k, v, *, causal=False):
    """清晰但会构造 N×N 中间矩阵的参考，返回与输入相同 dtype。"""
    _validate_inputs(q, k, v, causal)
    dtype = _accumulation_dtype(q)
    q_acc, k_acc, v_acc = (x.to(dtype=dtype) for x in (q, k, v))
    n, head_dim = q.shape[-2:]
    scores = (q_acc @ k_acc.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
    if causal:
        positions = torch.arange(n, device=q.device)
        allowed = positions[:, None] >= positions[None, :]
        scores = scores.masked_fill(~allowed, -torch.inf)
    probabilities = torch.softmax(scores, dim=-1)
    return (probabilities @ v_acc).to(dtype=q.dtype)


@torch.no_grad()
def online_attention(q, k, v, *, causal=False, block_q=32, block_k=32, trace=None):
    """分块数学原型：维护 m/l/acc，仅构造当前块的分数矩阵。

    如果两个块长都覆盖全序列，会退化成完整 N×N 分数块。
    trace 可传入空列表，收集每个分块及首个查询行的 m/l；这会增加
    GPU→CPU 同步，不能将带 trace 的运行当作性能结果。
    """
    _validate_inputs(q, k, v, causal)
    _validate_block(block_q, "block_q")
    _validate_block(block_k, "block_k")
    if trace is not None and not isinstance(trace, list):
        raise TypeError("trace must be a list or None")

    batch, heads, n, head_dim = q.shape
    dtype = _accumulation_dtype(q)
    q_acc, k_acc, v_acc = (x.to(dtype=dtype) for x in (q, k, v))
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    scale = 1.0 / math.sqrt(head_dim)

    for q_start in range(0, n, block_q):
        q_end = min(q_start + block_q, n)
        q_block = q_acc[:, :, q_start:q_end, :]
        scalar_shape = (batch, heads, q_end - q_start, 1)
        m = torch.full(scalar_shape, -torch.inf, dtype=dtype, device=q.device)
        l = torch.zeros(scalar_shape, dtype=dtype, device=q.device)
        acc = torch.zeros((*scalar_shape[:-1], head_dim), dtype=dtype, device=q.device)
        q_positions = torch.arange(q_start, q_end, device=q.device)

        for k_start in range(0, n, block_k):
            # 对当前查询块而言，后面的所有 key 都是未来位置，可以停止。
            if causal and k_start >= q_end:
                break
            k_end = min(k_start + block_k, n)
            k_block = k_acc[:, :, k_start:k_end, :]
            v_block = v_acc[:, :, k_start:k_end, :]
            scores = (q_block @ k_block.transpose(-2, -1)) * scale
            if causal:
                k_positions = torch.arange(k_start, k_end, device=q.device)
                allowed = q_positions[:, None] >= k_positions[None, :]
                scores = scores.masked_fill(~allowed, -torch.inf)

            m_new = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
            alpha = torch.exp(m - m_new)
            probabilities = torch.exp(scores - m_new)
            l_new = alpha * l + probabilities.sum(dim=-1, keepdim=True)
            acc = alpha * acc + probabilities @ v_block
            m, l = m_new, l_new

            if trace is not None:
                trace.append({
                    "q_start": q_start, "q_end": q_end,
                    "k_start": k_start, "k_end": k_end,
                    "score_shape": list(scores.shape),
                    "score_elements": scores.numel(),
                    "m_first_row": m[0, 0, 0, 0].item(),
                    "l_first_row": l[0, 0, 0, 0].item(),
                })

        # 非空 self-attention 的每个查询至少能看见 key 0，故分母非零。
        output[:, :, q_start:q_end, :] = (acc / l).to(dtype=q.dtype)
    return output
