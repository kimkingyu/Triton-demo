"""必须经过真实 FX/MLIR20/C++ Pass/JSON/Triton 链路的 GPU 验收。"""

import json

import pytest
import torch

from tensor_compiler import GuardError, UnsupportedGraphError, cache_info, clear_compilation_cache, compile_program, make_backend
from tensor_compiler.frontend import capture_graph
from tensor_compiler.interpreter import interpret_graph
from tensor_compiler.workloads import matmul_relu, residual_relu, softmax_decomposed, tiny_mlp


DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def tol(dtype):
    return {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else ({"rtol": 2e-3, "atol": 2e-3} if dtype == torch.float16 else {"rtol": 2e-2, "atol": 2e-2})


def check_paths(fn, inputs, root, off_count, on_count):
    expected = fn(*inputs)
    oracle = interpret_graph(capture_graph(fn, inputs), inputs)
    torch.testing.assert_close(oracle, expected, rtol=0, atol=0)
    off = compile_program(fn, inputs, fusion=False, artifact_root=root)
    on = compile_program(fn, inputs, fusion=True, artifact_root=root)
    torch.testing.assert_close(off(*inputs), expected, **tol(inputs[0].dtype))
    torch.testing.assert_close(on(*inputs), expected, **tol(inputs[0].dtype))
    assert off.kernel_count == off.last_launch_count == off_count
    assert on.kernel_count == on.last_launch_count == on_count
    assert off.compilation["eager_fallback"] is False and on.compilation["eager_fallback"] is False
    assert on.materialized_tensor_count <= off.materialized_tensor_count
    assert (on.artifact_directory / "ir" / "optimized.mlir").is_file()
    return off, on


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,n", [(1, 1), (3, 17), (17, 65)])
def test_compiler_e2e_residual(dtype, m, n, tmp_path):
    inputs = (torch.randn((m * 2, n * 2), device="cuda", dtype=dtype)[::2, ::2],
              torch.randn((m, n), device="cuda", dtype=dtype), torch.randn((n,), device="cuda", dtype=dtype))
    check_paths(residual_relu, inputs, tmp_path, 3, 1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(3, 1), (3, 17), (2, 257), (2, 2, 65)])
def test_compiler_e2e_softmax(dtype, shape, tmp_path):
    check_paths(softmax_decomposed, (torch.randn(shape, device="cuda", dtype=dtype),), tmp_path, 5, 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (17, 33, 65)])
def test_compiler_e2e_matmul(dtype, m, k, n, tmp_path):
    inputs = (torch.randn((k, m), device="cuda", dtype=dtype).t() * 0.1,
              torch.randn((n, k), device="cuda", dtype=dtype).t() * 0.1,
              torch.randn((n,), device="cuda", dtype=dtype) * 0.1)
    check_paths(matmul_relu, inputs, tmp_path, 3, 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compiler_e2e_tiny_mlp(dtype, tmp_path):
    shapes = [(7, 17), (17, 31), (31,), (31, 13), (13,)]
    inputs = tuple(torch.randn(shape, device="cuda", dtype=dtype) * 0.1 for shape in shapes)
    check_paths(tiny_mlp, inputs, tmp_path, 6, 2)


def test_compiler_e2e_cache_and_runtime_guards(tmp_path):
    clear_compilation_cache()
    inputs = tuple(torch.randn((3, 17), device="cuda") for _ in range(3))
    first = compile_program(residual_relu, inputs, artifact_root=tmp_path)
    replacement = tuple(torch.randn_like(value) for value in inputs)
    second = compile_program(residual_relu, replacement, artifact_root=tmp_path)
    assert first is second and cache_info()["hits"] == 1
    torch.testing.assert_close(second(*replacement), residual_relu(*replacement), **tol(torch.float32))
    clear_compilation_cache()
    disk = compile_program(residual_relu, replacement, artifact_root=tmp_path)
    assert disk.compilation["disk_artifact_reused"]
    with pytest.raises(GuardError):
        disk(*(value.half() for value in replacement))
    with pytest.raises(GuardError):
        disk(*(value.t() for value in replacement))
    with pytest.raises(GuardError):
        disk(*(value.cpu() for value in replacement))


def test_compiler_e2e_actual_artifacts_and_pass_dumps(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    _, program = check_paths(softmax_decomposed, (x,), tmp_path / "cache", 5, 1)
    report = program.export_artifacts(tmp_path / "proof")
    assert len(list((tmp_path / "proof" / "compiler_ir" / "ir" / "passes").glob("*.mlir"))) >= 6
    assert report["units"][0]["files"]["cubin"]["bytes"] > 0
    assert report["units"][0]["files"]["ptx"]["bytes"] > 0
    exported = json.loads((tmp_path / "proof" / "schedule.json").read_text(encoding="utf-8"))
    assert len(exported["units"]) == 1 and len(exported["nodes"]) == 5


def test_compiler_e2e_output_alias_contract(tmp_path):
    def fn(x, y):
        a = x + y
        b = x + y
        return x, a, a, b

    x, y = (torch.randn((3, 17), device="cuda") for _ in range(2))
    program = compile_program(fn, (x, y), artifact_root=tmp_path)
    passthrough, first, repeated, distinct = program(x, y)
    assert passthrough is x and first is repeated and first.data_ptr() != distinct.data_ptr()
    torch.testing.assert_close(first, distinct)
    frozen = distinct.clone()
    first.add_(1)
    torch.testing.assert_close(frozen, distinct)


@pytest.mark.parametrize("dtype", DTYPES)
def test_compiler_e2e_weak_scalar_constants(dtype, tmp_path):
    def fn(x):
        return torch.relu(x * 0.125 + 0.1)

    x = torch.randn((3, 17), device="cuda", dtype=dtype)
    check_paths(fn, (x,), tmp_path, 3, 1)


def test_compiler_e2e_dynamo_backend_executes_generated_gpu_code(tmp_path):
    torch._dynamo.reset()
    backend = make_backend(artifact_root=tmp_path)
    with torch.inference_mode():
        fn = torch.compile(residual_relu, backend=backend, fullgraph=True, dynamic=False)
        first = tuple(torch.randn((3, 17), device="cuda") for _ in range(3))
        torch.testing.assert_close(fn(*first), residual_relu(*first), **tol(torch.float32))
        second = tuple(torch.randn((5, 19), device="cuda") for _ in range(3))
        torch.testing.assert_close(fn(*second), residual_relu(*second), **tol(torch.float32))
    assert backend.compilation_count == 2
    assert all(program.last_launch_count == 1 and program.units[0].last_compiled is not None for program in backend.programs)


def test_compiler_e2e_unsupported_is_not_eager_fallback(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    with pytest.raises(UnsupportedGraphError, match="unsupported"):
        compile_program(torch.sin, (x,), artifact_root=tmp_path)
    with pytest.raises(UnsupportedGraphError, match="gradient|grad"):
        compile_program(torch.relu, (x.requires_grad_(),), artifact_root=tmp_path)


@pytest.mark.parametrize("dtype", DTYPES)
def test_compiler_e2e_rejects_lazy_negative_view_at_capture_and_call(dtype, tmp_path):
    def fn(x):
        return x + 1.0

    x = torch.tensor([1.0, 2.0, -3.0], device="cuda", dtype=dtype)
    lazy = torch._neg_view(x)
    assert lazy.is_neg() and lazy.data_ptr() == x.data_ptr() and lazy.stride() == x.stride()
    torch.testing.assert_close(lazy, -x, rtol=0, atol=0)
    with pytest.raises(UnsupportedGraphError, match="lazy"):
        compile_program(fn, (lazy,), artifact_root=tmp_path)
    program = compile_program(fn, (x,), artifact_root=tmp_path)
    with pytest.raises(GuardError, match="lazy"):
        program(lazy)
    graph = capture_graph(fn, (x,))
    with pytest.raises(GuardError):
        interpret_graph(graph, (lazy,))


def test_compiler_e2e_rejects_fake_storage_at_execution(tmp_path):
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.randn((3, 17), device="cuda")
    program = compile_program(torch.relu, (x,), artifact_root=tmp_path)
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(x)
    with pytest.raises(GuardError, match="real CUDA"):
        program(fake)


def test_compiler_e2e_nonzero_storage_offset_is_runtime_pointer_not_constant(tmp_path):
    first_base = torch.randn((7, 35), device="cuda")
    second_base = torch.randn((7, 35), device="cuda")
    first = first_base[1:7:2, 1:35:2]
    second = second_base[:6:2, :34:2]
    assert first.shape == second.shape and first.stride() == second.stride() and first.storage_offset() != second.storage_offset()
    program = compile_program(torch.relu, (first,), artifact_root=tmp_path)
    torch.testing.assert_close(program(first), torch.relu(first), **tol(first.dtype))
    torch.testing.assert_close(program(second), torch.relu(second), **tol(second.dtype))


def test_compiler_e2e_autocast_is_explicitly_rejected(tmp_path):
    def fn(a, b):
        return a @ b

    inputs = tuple(torch.randn((3, 3), device="cuda", dtype=torch.float16) for _ in range(2))
    program = compile_program(fn, inputs, artifact_root=tmp_path)
    graph = capture_graph(fn, inputs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert fn(*inputs).dtype == torch.bfloat16
        with pytest.raises(UnsupportedGraphError, match="autocast"):
            compile_program(fn, inputs, artifact_root=tmp_path)
        with pytest.raises(GuardError, match="autocast"):
            program(*inputs)
        with pytest.raises(GuardError, match="autocast"):
            interpret_graph(graph, inputs)
