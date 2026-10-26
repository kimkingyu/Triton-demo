"""真实 Triton Attention 前向验证；沿用预先规定的 dtype 误差阈值。"""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernel_lab.attention_experiments import get_attention_configs
from kernel_lab.attention_reference import dense_attention, online_attention
from kernel_lab.attention_triton import triton_attention


DTYPES = (torch.float16, torch.bfloat16)
SHAPES = (
    (1, 1, 1, 16), (1, 2, 17, 32), (2, 3, 31, 64), (1, 2, 33, 128),
    (1, 2, 65, 64), (1, 3, 129, 32), (2, 2, 257, 64), (1, 1, 127, 128),
)


def tolerance(dtype):
    return {"rtol": 2e-3, "atol": 2e-3} if dtype == torch.float16 else {"rtol": 2e-2, "atol": 2e-2}


def inputs(shape=(1, 1, 65, 64), dtype=torch.float16):
    return tuple(torch.randn(shape, dtype=dtype, device="cuda") for _ in range(3))


def sdpa_math(q, k, v, causal):
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_smoke(dtype, causal):
    q, k, v = inputs((1, 1, 128, 64), dtype)
    actual = triton_attention(q, k, v, causal=causal)
    torch.testing.assert_close(actual, sdpa_math(q, k, v, causal), **tolerance(dtype))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_shapes_and_references(shape, dtype, causal):
    q, k, v = inputs(shape, dtype)
    actual = triton_attention(q, k, v, causal=causal)
    references = (
        dense_attention(q, k, v, causal=causal),
        online_attention(q, k, v, causal=causal, block_q=16, block_k=32),
        sdpa_math(q, k, v, causal),
    )
    assert actual.is_cuda and actual.dtype == dtype and actual.shape == q.shape
    assert actual.is_contiguous() and not actual.requires_grad
    assert torch.isfinite(actual).all()
    for reference in references:
        torch.testing.assert_close(actual, reference, **tolerance(dtype))


@pytest.mark.parametrize("n", [1025, 4096])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_long_sequence(n, dtype, causal):
    q, k, v = inputs((1, 1, n, 64), dtype)
    actual = triton_attention(q, k, v, causal=causal)
    torch.testing.assert_close(actual, sdpa_math(q, k, v, causal), **tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_independent_strides(dtype, causal):
    b, h, n, d = 2, 3, 37, 64
    q = torch.randn((b, n, h, d), device="cuda", dtype=dtype).permute(0, 2, 1, 3)
    k = torch.randn((b, h, n, d * 2), device="cuda", dtype=dtype)[..., ::2]
    v = torch.randn((b, h, d, n), device="cuda", dtype=dtype).transpose(-1, -2)
    assert all(not x.is_contiguous() for x in (q, k, v))
    torch.testing.assert_close(triton_attention(q, k, v, causal=causal), dense_attention(q, k, v, causal=causal), **tolerance(dtype))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_offsets_and_broadcast_views(causal):
    b, h, n, d = 2, 3, 17, 32
    backing = torch.randn((b + 1, h + 1, n + 2, d + 4), device="cuda", dtype=torch.float16)
    q = backing[1:, 1:, 1:n + 1, 2:d + 2]
    k = torch.randn((1, 1, n, d), device="cuda", dtype=q.dtype).expand(b, h, n, d)
    v = torch.randn((1, h, n, d), device="cuda", dtype=q.dtype).expand(b, h, n, d)
    assert q.storage_offset() > 0 and k.stride(0) == 0 and v.stride(0) == 0
    torch.testing.assert_close(triton_attention(q, k, v, causal=causal), dense_attention(q, k, v, causal=causal), **tolerance(q.dtype))


@pytest.mark.parametrize("config", [(16, 16, 4, 1), (16, 64, 4, 1), (64, 32, 8, 1), (32, 64, 4, 2)])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_tile_choices(config, causal):
    q, k, v = inputs()
    bq, bk, warps, stages = config
    actual = triton_attention(q, k, v, causal=causal, block_q=bq, block_k=bk, num_warps=warps, num_stages=stages)
    torch.testing.assert_close(actual, dense_attention(q, k, v, causal=causal), **tolerance(q.dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_attention_triton_cpu_float64_oracle(dtype):
    q, k, v = inputs((1, 1, 7, 16), dtype)
    reference = dense_attention(q.cpu().double(), k.cpu().double(), v.cpu().double()).to(device="cuda", dtype=dtype)
    torch.testing.assert_close(triton_attention(q, k, v), reference, **tolerance(dtype))


def test_attention_triton_causal_direction_and_future_isolation():
    q = torch.zeros((1, 1, 33, 32), device="cuda", dtype=torch.float16)
    k = torch.zeros_like(q)
    v = torch.arange(1, 34, device="cuda", dtype=q.dtype).view(1, 1, 33, 1).expand_as(q)
    expected = ((torch.arange(1, 34, device="cuda", dtype=torch.float32) + 1) / 2).half().view(1, 1, 33, 1).expand_as(q)
    original = triton_attention(q, k, v, causal=True)
    torch.testing.assert_close(original, expected, **tolerance(q.dtype))
    changed = v.clone()
    changed[:, :, -1] = 1000
    updated = triton_attention(q, k, changed, causal=True)
    torch.testing.assert_close(original[:, :, :-1], updated[:, :, :-1], rtol=0, atol=0)


def test_attention_triton_uniform_scores():
    q, _, v = inputs()
    k = torch.zeros_like(q)
    expected = v.float().mean(dim=-2, keepdim=True).half().expand_as(v)
    torch.testing.assert_close(triton_attention(q, k, v), expected, **tolerance(q.dtype))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_large_scores(causal):
    n, d = 17, 16
    q = torch.full((1, 1, n, d), 20.0, device="cuda", dtype=torch.float16)
    k = torch.arange(1, n + 1, device="cuda", dtype=q.dtype).view(1, 1, n, 1).expand_as(q)
    v = torch.randn_like(q)
    actual = triton_attention(q, k, v, causal=causal)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, dense_attention(q, k, v, causal=causal), **tolerance(q.dtype))


def test_attention_triton_nondefault_stream_and_unchanged_inputs():
    q, k, v = inputs()
    copies = tuple(x.clone() for x in (q, k, v))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = triton_attention(q, k, v, causal=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(actual, dense_attention(q, k, v, causal=True), **tolerance(q.dtype))
    for value, copy in zip((q, k, v), copies):
        torch.testing.assert_close(value, copy, rtol=0, atol=0)


def test_attention_triton_cuda_graph_replay():
    q, k, v = inputs()
    for _ in range(3):
        triton_attention(q, k, v, causal=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = triton_attention(q, k, v, causal=True)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, dense_attention(q, k, v, causal=True), **tolerance(q.dtype))
    q.add_(0.125)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, dense_attention(q, k, v, causal=True), **tolerance(q.dtype))


def test_attention_triton_rejects_bad_shapes():
    q, k, v = inputs()
    with pytest.raises(ValueError, match="equal q/k/v shapes"):
        triton_attention(q, k[:, :, :-1], v)
    with pytest.raises(ValueError, match="shape"):
        triton_attention(q.squeeze(0), k.squeeze(0), v.squeeze(0))
    with pytest.raises(ValueError, match="nonempty"):
        triton_attention(q[:, :, :0], k[:, :, :0], v[:, :, :0])


def test_attention_triton_rejects_bad_types():
    q, k, v = inputs()
    with pytest.raises(TypeError, match="torch.Tensor"):
        triton_attention(None, k, v)
    with pytest.raises(TypeError, match="same dtype"):
        triton_attention(q, k.bfloat16(), v)
    with pytest.raises(TypeError, match="float16 and bfloat16"):
        triton_attention(q.float(), k.float(), v.float())


@pytest.mark.parametrize("d", [8, 24, 96])
def test_attention_triton_rejects_head_dimension(d):
    with pytest.raises(ValueError, match="head dimension"):
        triton_attention(*inputs((1, 1, 17, d)))


def test_attention_triton_rejects_sequence_outside_current_scope():
    with pytest.raises(ValueError, match="4096"):
        triton_attention(*inputs((1, 1, 4097, 16)))


@pytest.mark.parametrize("bq,bk", [(0, 32), (24, 32), (128, 32), (32, 0), (32, 24), (32, 128)])
def test_attention_triton_rejects_tile_configuration(bq, bk):
    with pytest.raises(ValueError, match="power of two"):
        triton_attention(*inputs(), block_q=bq, block_k=bk)


@pytest.mark.parametrize("kwargs", [
    {"num_warps": 0}, {"num_warps": 3}, {"num_warps": 4.0}, {"num_warps": True},
    {"num_stages": 0}, {"num_stages": 3}, {"num_stages": 1.0}, {"num_stages": True},
])
def test_attention_triton_rejects_launch_configuration(kwargs):
    with pytest.raises(ValueError, match="num_warps|num_stages"):
        triton_attention(*inputs(), **kwargs)


def test_attention_triton_rejects_cpu_inputs():
    q = torch.ones((1, 1, 17, 32), dtype=torch.float16)
    with pytest.raises(ValueError, match="CUDA"):
        triton_attention(q, q, q)


@pytest.mark.parametrize("causal", [None, 1, "yes"])
def test_attention_triton_rejects_nonboolean_causal(causal):
    with pytest.raises(TypeError, match="causal"):
        triton_attention(*inputs(), causal=causal)


def test_attention_triton_rejects_gradients():
    q, k, v = inputs()
    with pytest.raises(ValueError, match="forward-only"):
        triton_attention(q.requires_grad_(), k, v)


@pytest.mark.parametrize("config", get_attention_configs("k-stages"), ids=lambda config: config.name)
@pytest.mark.parametrize("shape", [(1, 1, 1, 16), (1, 2, 257, 64), (1, 2, 1024, 64), (1, 1, 33, 128)])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_triton_k_stage_fixed_design(config, shape, dtype, causal):
    """性能样例与 N=1/D=128 尾块均先过数值关，不靠调宽误差阈值。"""
    torch.manual_seed(9876)
    torch.cuda.manual_seed_all(9876)
    q, k, v = inputs(shape, dtype)
    actual = triton_attention(q, k, v, causal=causal, **config.parameters())
    assert actual.shape == q.shape and actual.dtype == dtype and actual.is_cuda
    assert torch.isfinite(actual).all()
    for reference in (dense_attention(q, k, v, causal=causal), sdpa_math(q, k, v, causal)):
        torch.testing.assert_close(actual, reference, **tolerance(dtype))
