"""真实 GPU 测试；没有 CUDA 时明确失败，不用全部 skip 冒充通过。"""

import pytest
import torch

from kernel_lab import matmul, softmax, vector_add


DTYPES = (torch.float32, torch.float16, torch.bfloat16)




def tolerance(dtype):
    # 阈值预先按数值类型确定，不根据是否通过临时放宽。
    if dtype == torch.float32:
        return {"rtol": 2e-5, "atol": 1e-6}
    if dtype == torch.float16:
        return {"rtol": 2e-3, "atol": 2e-3}
    return {"rtol": 2e-2, "atol": 2e-2}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", [0, 1, 17, 255, 256, 257, 4097, 98433])
def test_vector_add_sizes(size, dtype):
    x = torch.randn(size, device="cuda", dtype=dtype)
    y = torch.randn_like(x)
    result = vector_add(x, y)
    assert result.is_cuda and result.dtype == dtype and result.shape == x.shape
    torch.testing.assert_close(result, x + y, rtol=0, atol=0)


@pytest.mark.parametrize("block", [32, 128, 512, 1024])
def test_vector_add_block_choices(block):
    x = torch.randn(1009, device="cuda")
    y = torch.randn_like(x)
    torch.testing.assert_close(vector_add(x, y, block_size=block), x + y, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(0, 128), (3, 0), (1, 1), (7, 31), (9, 128), (33, 257), (17, 1025), (4, 4096)])
def test_softmax_shapes(shape, dtype):
    x = torch.randn(shape, device="cuda", dtype=dtype)
    result = softmax(x)
    reference = torch.softmax(x.float(), dim=-1).to(dtype)
    assert result.is_cuda and result.dtype == dtype and result.shape == x.shape
    torch.testing.assert_close(result, reference, **tolerance(dtype))
    if shape[0] and shape[1]:
        assert torch.isfinite(result).all()
        row_tol = 1e-5 if dtype == torch.float32 else (2e-3 if dtype == torch.float16 else 7e-3)
        torch.testing.assert_close(result.float().sum(-1), torch.ones(shape[0], device="cuda"), rtol=0, atol=row_tol)


@pytest.mark.parametrize("dtype", DTYPES)
def test_softmax_large_values_and_strides(dtype):
    backing = (torch.randn((67, 62), device="cuda") * 15 + 1000).to(dtype)
    x = backing.t()[:, ::2]
    assert not x.is_contiguous()
    torch.testing.assert_close(softmax(x), torch.softmax(x.float(), dim=-1).to(dtype), **tolerance(dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,n,k", [(0, 32, 64), (16, 32, 0), (5, 0, 7), (1, 1, 1), (32, 32, 32), (127, 257, 65), (64, 96, 128), (129, 67, 97), (128, 128, 256)])
def test_matmul_shapes(m, n, k, dtype):
    a = torch.randn((m, k), device="cuda", dtype=dtype)
    b = torch.randn((k, n), device="cuda", dtype=dtype)
    result = matmul(a, b)
    reference = (a.float() @ b.float()).to(dtype)
    assert result.shape == (m, n) and result.is_cuda and result.dtype == dtype
    torch.testing.assert_close(result, reference, **tolerance(dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matmul_strided_inputs(dtype):
    a = torch.randn((65, 127), device="cuda", dtype=dtype).t()
    b = torch.randn((67, 65), device="cuda", dtype=dtype).t()
    assert not a.is_contiguous() and not b.is_contiguous()
    torch.testing.assert_close(matmul(a, b), (a.float() @ b.float()).to(dtype), **tolerance(dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matmul_float64_oracle(dtype):
    a = torch.randn((5, 9), device="cuda", dtype=dtype)
    b = torch.randn((9, 7), device="cuda", dtype=dtype)
    reference = (a.cpu().double() @ b.cpu().double()).to(device="cuda", dtype=dtype)
    torch.testing.assert_close(matmul(a, b), reference, **tolerance(dtype))


@pytest.mark.parametrize("config", [(16, 32, 32, 4, 1), (32, 64, 16, 4, 2), (64, 32, 64, 8, 2)])
def test_matmul_tile_choices(config):
    a = torch.randn((67, 97), device="cuda", dtype=torch.float16)
    b = torch.randn((97, 35), device="cuda", dtype=torch.float16)
    bm, bn, bk, warps, stages = config
    result = matmul(a, b, block_m=bm, block_n=bn, block_k=bk, num_warps=warps, num_stages=stages)
    torch.testing.assert_close(result, (a.float() @ b.float()).half(), **tolerance(a.dtype))


def test_nondefault_stream_and_unchanged_inputs():
    a = torch.randn((17, 33), device="cuda", dtype=torch.float16)
    b = torch.randn((33, 19), device="cuda", dtype=torch.float16)
    original = a.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        product = matmul(a, b)
        probabilities = softmax(a)
        doubled = vector_add(a.flatten(), a.flatten())
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(product, (a.float() @ b.float()).half(), **tolerance(a.dtype))
    torch.testing.assert_close(probabilities, torch.softmax(a.float(), -1).half(), **tolerance(a.dtype))
    torch.testing.assert_close(doubled, a.flatten() + a.flatten(), rtol=0, atol=0)
    torch.testing.assert_close(a, original, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["add", "softmax", "matmul"])
def test_cpu_inputs_rejected(operation):
    x = torch.ones(4)
    with pytest.raises(ValueError, match="CUDA"):
        if operation == "add":
            vector_add(x, x)
        elif operation == "softmax":
            softmax(x.reshape(2, 2))
        else:
            matmul(x.reshape(2, 2), x.reshape(2, 2))


def test_vector_add_rejects_bad_inputs():
    x = torch.ones(8, device="cuda")
    with pytest.raises(ValueError, match="equal shapes"):
        vector_add(x, x[:3])
    with pytest.raises(ValueError, match="contiguous"):
        vector_add(x[::2], x[::2])
    with pytest.raises(ValueError, match="one-dimensional"):
        vector_add(x.reshape(2, 4), x.reshape(2, 4))
    with pytest.raises(TypeError, match="same dtype"):
        vector_add(x, x.half())
    with pytest.raises(ValueError, match="power of two"):
        vector_add(x, x, block_size=100)


def test_softmax_rejects_unsupported_inputs():
    with pytest.raises(ValueError, match="two-dimensional"):
        softmax(torch.ones(4, device="cuda"))
    with pytest.raises(ValueError, match="4096"):
        softmax(torch.ones((1, 4097), device="cuda"))
    with pytest.raises(TypeError, match="unsupported dtype"):
        softmax(torch.ones((2, 3), device="cuda", dtype=torch.int32))


def test_matmul_rejects_unsupported_inputs():
    a = torch.ones((16, 16), device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="inner dimensions"):
        matmul(a, a[:8])
    with pytest.raises(TypeError, match="float16 and bfloat16"):
        matmul(a.float(), a.float())
    with pytest.raises(ValueError, match="power of two"):
        matmul(a, a, block_m=24)
    with pytest.raises(ValueError, match="num_warps"):
        matmul(a, a, num_warps=3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_baseline_uses_matching_accumulation(dtype):
    """回归测试：基线不能开启会改变数值语义的低精度归约。"""
    assert not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    a = torch.randn((127, 65), device="cuda", dtype=dtype)
    b = torch.randn((65, 257), device="cuda", dtype=dtype)
    reference = (a.float() @ b.float()).to(dtype)
    torch.testing.assert_close(a @ b, reference, **tolerance(dtype))
