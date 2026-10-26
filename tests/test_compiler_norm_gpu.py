"""RMSNorm / SiLU / FFN 的真实 FX→MLIR→Triton GPU 功能验收。"""

import pytest
import torch
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_compiler import compile_program, make_backend
from tensor_compiler.frontend import capture_graph
from tensor_compiler.interpreter import interpret_graph
from tensor_compiler.workloads import ffn, rms_norm_workload, swiglu


DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def tol(dtype):
    # Same base tolerances as the original compiler tests, not widened for norm.
    return {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else (
        {"rtol": 2e-3, "atol": 2e-3} if dtype == torch.float16 else {"rtol": 2e-2, "atol": 2e-2})


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1,), (3, 17), (2, 257), (2, 2, 65), (1, 2, 3, 33)])
@pytest.mark.parametrize("seed", [13, 41])
def test_norm_gpu_tail_rank_and_seed(dtype, shape, seed, tmp_path):
    torch.manual_seed(seed)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    w = torch.randn(shape[-1], device="cuda", dtype=dtype)
    expected = rms_norm_workload(x, w)
    program = compile_program(rms_norm_workload, (x, w), artifact_root=tmp_path)
    actual = program(x, w)
    torch.testing.assert_close(actual, expected, **tol(dtype))
    assert actual.shape == x.shape and actual.dtype == dtype and actual.is_contiguous()
    assert program.kernel_count == program.last_launch_count == 1
    assert program.schedule["units"][0]["kind"] == "rms_norm"
    assert program.schedule["units"][0]["domain_shape"] == list(shape)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["zero", "tiny", "constant"])
@pytest.mark.parametrize("fusion", [False, True])
def test_norm_gpu_zero_small_variance(dtype, mode, fusion, tmp_path):
    if mode == "zero":
        x = torch.zeros(3, 257, device="cuda", dtype=dtype)
    elif mode == "tiny":
        x = (torch.arange(771, device="cuda", dtype=torch.float32).reshape(3, 257) % 7 * 1e-7).to(dtype)
    else:
        x = torch.full((3, 257), 0.25, device="cuda", dtype=dtype)
    w = torch.linspace(-1.5, 2.0, 257, device="cuda", dtype=dtype)
    program = compile_program(rms_norm_workload, (x, w), fusion=fusion, artifact_root=tmp_path)
    torch.testing.assert_close(program(x, w), rms_norm_workload(x, w), **tol(dtype))
    assert program.kernel_count == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_norm_affine_cast_order_is_observable(dtype, tmp_path):
    torch.manual_seed(19)
    x, w = torch.randn(13, 257, device="cuda", dtype=dtype), torch.randn(257, device="cuda", dtype=dtype)
    up = x.float()
    normalized = up * torch.rsqrt(up.square().mean(-1, keepdim=True) + 1e-6)
    final_only = (normalized * w.float()).to(dtype)
    wrong_pre_weight = normalized.to(dtype) * w
    native = rms_norm_workload(x, w)
    # Native runtime evidence: exact match is required here, not a loose tol.
    torch.testing.assert_close(native, final_only, rtol=0, atol=0)
    assert torch.count_nonzero(native != wrong_pre_weight) > 0
    graph = capture_graph(rms_norm_workload, (x, w))
    torch.testing.assert_close(interpret_graph(graph, (x, w)), native, rtol=0, atol=0)
    program = compile_program(rms_norm_workload, (x, w), artifact_root=tmp_path)
    actual = program(x, w)
    torch.testing.assert_close(actual, native, **tol(dtype))
    # Ignore only values within a rounding boundary: most outputs must retain
    # the native bit pattern, decisively rejecting a cast before the weight.
    assert (actual == native).float().mean().item() > 0.995
    assert torch.count_nonzero(actual != wrong_pre_weight) > actual.numel() // 10


@pytest.mark.parametrize("dtype", DTYPES)
def test_norm_gpu_noncontiguous_input_weight_and_replacement(dtype, tmp_path):
    torch.manual_seed(53)
    x = torch.randn(6, 51, device="cuda", dtype=dtype)[::2, ::3]
    w = torch.randn(34, device="cuda", dtype=dtype)[::2]
    program = compile_program(rms_norm_workload, (x, w), artifact_root=tmp_path)
    torch.testing.assert_close(program(x, w), rms_norm_workload(x, w), **tol(dtype))
    replacement = torch.randn(6, 51, device="cuda", dtype=dtype)[::2, ::3]
    weight2 = torch.randn(34, device="cuda", dtype=dtype)[::2]
    torch.testing.assert_close(program(replacement, weight2), rms_norm_workload(replacement, weight2), **tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fusion", [False, True])
def test_swiglu_gpu_per_node_rounding(dtype, fusion, tmp_path):
    torch.manual_seed(61)
    gate, up = (torch.randn(7, 65, device="cuda", dtype=dtype) for _ in range(2))
    program = compile_program(swiglu, (gate, up), fusion=fusion, artifact_root=tmp_path)
    actual = program(gate, up)
    torch.testing.assert_close(actual, swiglu(gate, up), **tol(dtype))
    assert program.kernel_count == (1 if fusion else 2)
    if dtype != torch.float32:
        # SiLU is materialized in the source dtype before the multiply even
        # when both original nodes are inside one generated kernel.
        reference = (F.silu(gate.float()).to(dtype).float() * up.float()).to(dtype)
        torch.testing.assert_close(actual, reference, **tol(dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fusion", [False, True])
def test_silu_gpu_matmul_epilogue(dtype, fusion, tmp_path):
    def fn(a, b):
        return F.silu(a @ b) * 0.25
    inputs = (torch.randn(5, 17, device="cuda", dtype=dtype) * 0.1,
              torch.randn(17, 33, device="cuda", dtype=dtype) * 0.1)
    program = compile_program(fn, inputs, fusion=fusion, artifact_root=tmp_path)
    torch.testing.assert_close(program(*inputs), fn(*inputs), **tol(dtype))
    assert program.kernel_count == (1 if fusion else 3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fusion", [False, True])
def test_norm_stays_outside_pointwise_fusion(dtype, fusion, tmp_path):
    def fn(x, w):
        return F.silu(F.rms_norm(x, (17,), w, 1e-6)) + x
    inputs = (torch.randn(3, 17, device="cuda", dtype=dtype), torch.randn(17, device="cuda", dtype=dtype))
    program = compile_program(fn, inputs, fusion=fusion, artifact_root=tmp_path)
    torch.testing.assert_close(program(*inputs), fn(*inputs), **tol(dtype))
    assert program.kernel_count == (2 if fusion else 3)
    assert program.schedule["units"][0]["kind"] == "rms_norm"
    assert len(program.schedule["units"][0]["nodes"]) == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("seed", [71, 83])
def test_ffn_gpu_small_shapes(dtype, fusion, seed, tmp_path):
    torch.manual_seed(seed)
    inputs = tuple(torch.randn(shape, device="cuda", dtype=dtype) * 0.1 for shape in
                   [(5, 17), (17,), (17, 33), (17, 33), (33, 17)])
    program = compile_program(ffn, inputs, fusion=fusion, artifact_root=tmp_path)
    expected = ffn(*inputs)
    torch.testing.assert_close(program(*inputs), expected, **tol(dtype))
    torch.testing.assert_close(interpret_graph(capture_graph(ffn, inputs), inputs), expected, rtol=0, atol=0)
    norms = [u for u in program.schedule["units"] if u["kind"] == "rms_norm"]
    assert len(norms) == 1 and len(norms[0]["nodes"]) == 1
    assert program.kernel_count == program.last_launch_count
    if not fusion:
        assert program.kernel_count == 7


@pytest.mark.parametrize("fn,shapes,dtype", [
    (rms_norm_workload, [(3, 17), (17,)], torch.float32),
    (swiglu, [(3, 17), (3, 17)], torch.float16),
    (ffn, [(3, 17), (17,), (17, 31), (17, 31), (31, 17)], torch.float16),
])
@pytest.mark.parametrize("fusion", [False, True])
def test_norm_silu_ffn_torch_compile_fullgraph(fn, shapes, dtype, fusion, tmp_path):
    torch._dynamo.reset()
    inputs = tuple(torch.randn(shape, device="cuda", dtype=dtype) * 0.1 for shape in shapes)
    backend = make_backend(fusion=fusion, artifact_root=tmp_path)
    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(*inputs), fn(*inputs), **tol(dtype))
    # A second call with different data validates explicit weight arguments.
    replacement = tuple(torch.randn_like(value) * 0.1 for value in inputs)
    torch.testing.assert_close(compiled(*replacement), fn(*replacement), **tol(dtype))


def test_norm_gpu_make_fx_fused_overload(tmp_path):
    inputs = (torch.randn(3, 17, device="cuda", dtype=torch.float16),
              torch.randn(17, device="cuda", dtype=torch.float16))
    gm = make_fx(rms_norm_workload)(*inputs)
    program = compile_program(gm, inputs, artifact_root=tmp_path)
    torch.testing.assert_close(program(*inputs), rms_norm_workload(*inputs), **tol(torch.float16))
