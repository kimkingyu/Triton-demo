"""Attention 数学验证；实际计算包含 CUDA，不以性能提升作为通过条件。"""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernel_lab.attention_reference import dense_attention, online_attention


DTYPES = (torch.float32, torch.float16, torch.bfloat16)
SHAPES = ((1, 1, 1, 16), (1, 1, 17, 32), (2, 3, 31, 32), (1, 2, 65, 64), (1, 2, 129, 64))


def tolerance(dtype):
    if dtype == torch.float64:
        return {"rtol": 1e-10, "atol": 1e-12}
    if dtype == torch.float32:
        return {"rtol": 1e-4, "atol": 1e-5}
    if dtype == torch.float16:
        return {"rtol": 2e-3, "atol": 2e-3}
    return {"rtol": 2e-2, "atol": 2e-2}


def inputs(shape=(1, 1, 17, 16), dtype=torch.float32, device="cuda"):
    return tuple(torch.randn(shape, device=device, dtype=dtype) for _ in range(3))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_dense_online_and_sdpa(shape, dtype, causal):
    q, k, v = inputs(shape, dtype)
    dense = dense_attention(q, k, v, causal=causal)
    online = online_attention(q, k, v, causal=causal, block_q=16, block_k=13)
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        reference = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    for result in (dense, online):
        assert result.is_cuda and result.shape == q.shape and result.dtype == dtype
        assert not result.requires_grad and torch.isfinite(result).all()
        torch.testing.assert_close(result, reference, **tolerance(dtype))
    torch.testing.assert_close(online, dense, **tolerance(dtype))


@pytest.mark.parametrize("blocks", [(1, 1), (7, 13), (16, 16), (128, 128), (9, 64)])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_independent_of_block_partition(blocks, causal):
    q, k, v = inputs()
    bq, bk = blocks
    actual = online_attention(q, k, v, causal=causal, block_q=bq, block_k=bk)
    torch.testing.assert_close(actual, dense_attention(q, k, v, causal=causal), **tolerance(q.dtype))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_gpu_matches_cpu_float64(causal):
    q, k, v = inputs((1, 2, 7, 5), torch.float64)
    reference = dense_attention(q.cpu(), k.cpu(), v.cpu(), causal=causal)
    actual = online_attention(q, k, v, causal=causal, block_q=3, block_k=2)
    torch.testing.assert_close(actual.cpu(), reference, **tolerance(torch.float64))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_noncontiguous_inputs(causal):
    values = tuple(torch.randn((1, 2, 64, 31), device="cuda").transpose(-1, -2)[..., ::2] for _ in range(3))
    assert all(not value.is_contiguous() for value in values)
    actual = online_attention(*values, causal=causal, block_q=7, block_k=11)
    torch.testing.assert_close(actual, dense_attention(*values, causal=causal), **tolerance(torch.float32))


def test_attention_causal_mask_means_prefix_average():
    q = torch.zeros((1, 1, 5, 4), device="cuda")
    k = torch.zeros_like(q)
    v = torch.arange(1, 6, device="cuda", dtype=torch.float32).view(1, 1, 5, 1).expand_as(q)
    expected = (torch.arange(1, 6, device="cuda", dtype=torch.float32) + 1) / 2
    expected = expected.view(1, 1, 5, 1).expand_as(q)
    torch.testing.assert_close(online_attention(q, k, v, causal=True, block_q=2, block_k=3), expected, **tolerance(q.dtype))
    changed = v.clone()
    changed[:, :, -1] = 1000
    original = online_attention(q, k, v, causal=True)
    updated = online_attention(q, k, changed, causal=True)
    torch.testing.assert_close(original[:, :, :-1], updated[:, :, :-1], rtol=0, atol=0)


def test_attention_uniform_scores_return_mean_value():
    q, _, v = inputs()
    k = torch.zeros_like(q)
    expected = v.mean(dim=-2, keepdim=True).expand_as(v)
    torch.testing.assert_close(online_attention(q, k, v, block_q=3, block_k=4), expected, **tolerance(q.dtype))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_large_scores_stay_finite(causal):
    n, d = 17, 16
    q = torch.full((1, 1, n, d), 1000.0, device="cuda")
    k = torch.arange(1, n + 1, device="cuda", dtype=torch.float32).view(1, 1, n, 1).expand_as(q)
    v = torch.randn_like(q)
    result = online_attention(q, k, v, causal=causal, block_q=3, block_k=5)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, dense_attention(q, k, v, causal=causal), **tolerance(q.dtype))


def test_attention_common_key_shift_does_not_change_softmax():
    q, k, v = inputs((1, 1, 7, 5), torch.float64)
    before = online_attention(q, k, v, block_q=3, block_k=2)
    shifted = online_attention(q, k + 0.75, v, block_q=3, block_k=2)
    torch.testing.assert_close(before, shifted, **tolerance(q.dtype))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_trace_has_bounded_score_blocks(causal):
    q, k, v = inputs((1, 2, 17, 16))
    trace = []
    online_attention(q, k, v, causal=causal, block_q=5, block_k=7, trace=trace)
    assert trace
    assert max(item["score_elements"] for item in trace) <= 1 * 2 * 5 * 7
    maxima = {}
    for item in trace:
        if causal:
            assert item["k_start"] < item["q_end"]
        previous = maxima.get(item["q_start"], -float("inf"))
        assert item["m_first_row"] >= previous
        assert item["l_first_row"] >= 1.0
        maxima[item["q_start"]] = item["m_first_row"]


@pytest.mark.parametrize("function", [dense_attention, online_attention])
def test_attention_rejects_invalid_shapes(function):
    q, k, v = inputs()
    with pytest.raises(ValueError, match="equal q/k/v shapes"):
        function(q, k[:, :, :-1], v)
    with pytest.raises(ValueError, match="shape"):
        function(q.squeeze(0), k.squeeze(0), v.squeeze(0))
    with pytest.raises(ValueError, match="nonempty"):
        function(q[:, :, :0], k[:, :, :0], v[:, :, :0])


@pytest.mark.parametrize("function", [dense_attention, online_attention])
def test_attention_rejects_invalid_types_devices_or_gradients(function):
    q, k, v = inputs()
    with pytest.raises(TypeError, match="torch.Tensor"):
        function(None, k, v)
    with pytest.raises(TypeError, match="floating dtype"):
        function(q, k.double(), v)
    with pytest.raises(TypeError, match="floating dtype"):
        function(q.int(), k.int(), v.int())
    with pytest.raises(ValueError, match="same device"):
        function(q, k.cpu(), v)
    with pytest.raises(TypeError, match="causal"):
        function(q, k, v, causal=1)
    with pytest.raises(ValueError, match="forward-only"):
        function(q.requires_grad_(), k, v)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("function", [dense_attention, online_attention])
def test_attention_rejects_nonfinite_inputs(function, value):
    q, k, v = inputs()
    v[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        function(q, k, v)


@pytest.mark.parametrize("bad_block", [0, -1, True, 2.5])
def test_attention_rejects_invalid_block_size(bad_block):
    q, k, v = inputs()
    with pytest.raises((TypeError, ValueError), match="block_q"):
        online_attention(q, k, v, block_q=bad_block)
    with pytest.raises((TypeError, ValueError), match="block_k"):
        online_attention(q, k, v, block_k=bad_block)


def test_attention_rejects_invalid_trace_type():
    with pytest.raises(TypeError, match="trace"):
        online_attention(*inputs(), trace={})
