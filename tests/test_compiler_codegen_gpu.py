"""仅测试后端 lowering 的人工 IR 单元；完整编译链另由端到端测试验证。"""

import pytest
import torch

from tensor_compiler.contract import GuardError
from tensor_compiler.runtime import CompiledProgram


DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def tensor_spec(value, index):
    return {"id": f"arg{index}", "shape": list(value.shape), "strides": list(value.stride()),
            "dtype": str(value.dtype).removeprefix("torch."), "device": str(value.device), "requires_grad": False}


def node(name, op, args, shape, dtype, attrs=None):
    return {"id": name, "op": op, "inputs": args, "shape": list(shape), "dtype": str(dtype).removeprefix("torch."), "attrs": attrs or {}}


def schedule(inputs, nodes, outputs, domain, kind, output_kind="tensor"):
    return {"schema_version": 1, "name": "main", "inputs": [tensor_spec(value, i) for i, value in enumerate(inputs)],
            "nodes": nodes, "outputs": outputs, "output_kind": output_kind,
            "units": [{"id": "unit0", "kind": kind, "inputs": [f"arg{i}" for i in range(len(inputs))],
                       "outputs": list(dict.fromkeys(outputs)), "nodes": [value["id"] for value in nodes], "domain_shape": list(domain)}]}


def tolerance(dtype):
    if dtype == torch.float32:
        return {"rtol": 1e-5, "atol": 1e-6}
    return {"rtol": 2e-3, "atol": 2e-3} if dtype == torch.float16 else {"rtol": 2e-2, "atol": 2e-2}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 1), (3, 17), (7, 65)])
def test_compiler_codegen_gpu_pointwise(dtype, shape, tmp_path):
    m, n = shape
    x = torch.randn((m * 2, n * 3), device="cuda", dtype=dtype)[::2, ::3]
    y = torch.randn_like(x)
    bias = torch.randn((n,), device="cuda", dtype=dtype)
    nodes = [node("v0", "add", ["arg0", "arg1"], shape, dtype),
             node("v1", "add", ["v0", "arg2"], shape, dtype),
             node("v2", "relu", ["v1"], shape, dtype)]
    program = CompiledProgram(schedule((x, y, bias), nodes, ["v2"], shape, "pointwise"), tmp_path)
    actual = program(x, y, bias)
    torch.testing.assert_close(actual, torch.relu(x + y + bias), **tolerance(dtype))
    assert program.last_launch_count == program.kernel_count == 1
    assert program.materialized_tensor_count == 1 and actual.is_contiguous()
    # 使用相同 stride 的新底层数据，验证地址与数值没有被冻结进编译对象。
    replacement = torch.randn((m * 2, n * 3), device="cuda", dtype=dtype)[::2, ::3]
    torch.testing.assert_close(program(replacement, y, bias), torch.relu(replacement + y + bias), **tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(3, 1), (2, 17), (3, 257), (2, 2, 65)])
def test_compiler_codegen_gpu_row_region(dtype, shape, tmp_path):
    x = torch.randn(shape, device="cuda", dtype=dtype)
    reduced = (*shape[:-1], 1)
    attrs = {"axis": -1, "keepdim": True}
    nodes = [node("v0", "amax", ["arg0"], reduced, dtype, attrs),
             node("v1", "sub", ["arg0", "v0"], shape, dtype),
             node("v2", "exp", ["v1"], shape, dtype),
             node("v3", "sum", ["v2"], reduced, dtype, attrs),
             node("v4", "div", ["v2", "v3"], shape, dtype)]
    program = CompiledProgram(schedule((x,), nodes, ["v4"], shape, "row"), tmp_path)
    e = torch.exp(x - torch.amax(x, dim=-1, keepdim=True))
    expected = e / torch.sum(e, dim=-1, keepdim=True)
    torch.testing.assert_close(program(x), expected, **tolerance(dtype))
    assert program.last_launch_count == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (17, 33, 65), (32, 64, 32), (5, 17, 7)])
def test_compiler_codegen_gpu_matmul_epilogue(dtype, m, k, n, tmp_path):
    a = torch.randn((k, m), device="cuda", dtype=dtype).t()
    b = torch.randn((n, k), device="cuda", dtype=dtype).t()
    bias = torch.randn((n,), device="cuda", dtype=dtype)
    nodes = [node("v0", "matmul", ["arg0", "arg1"], (m, n), dtype),
             node("v1", "add", ["v0", "arg2"], (m, n), dtype),
             node("v2", "relu", ["v1"], (m, n), dtype)]
    program = CompiledProgram(schedule((a, b, bias), nodes, ["v2"], (m, n), "matmul"), tmp_path)
    torch.testing.assert_close(program(a, b, bias), torch.relu(a @ b + bias), **tolerance(dtype))
    assert program.last_launch_count == 1


def test_compiler_codegen_gpu_preserves_output_alias_classes(tmp_path):
    x, y = (torch.randn((7, 13), device="cuda") for _ in range(2))
    nodes = [node("v0", "add", ["arg0", "arg1"], x.shape, x.dtype), node("v1", "add", ["arg0", "arg1"], x.shape, x.dtype)]
    graph = schedule((x, y), nodes, ["v0", "v0", "v1"], x.shape, "pointwise", "tuple")
    program = CompiledProgram(graph, tmp_path)
    first, repeated, distinct = program(x, y)
    assert first is repeated and distinct.data_ptr() != first.data_ptr()
    torch.testing.assert_close(first, distinct)
    old_distinct = distinct.clone()
    first.add_(1)
    torch.testing.assert_close(distinct, old_distinct)


def test_compiler_codegen_gpu_guards_and_actual_artifacts(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    graph = schedule((x,), [node("v0", "relu", ["arg0"], x.shape, x.dtype)], ["v0"], x.shape, "pointwise")
    program = CompiledProgram(graph, tmp_path / "program")
    with pytest.raises(GuardError):
        program(x.half())
    with pytest.raises(GuardError):
        program(x.t())
    with pytest.raises(GuardError):
        program(x.cpu())
    program(x)
    report = program.export_artifacts(tmp_path / "artifacts")
    assert report["units"][0]["files"]["ptx"]["bytes"] > 0
    assert report["last_host_dispatch_count"] == 1


def test_compiler_codegen_gpu_relu_nan_and_signed_zero(tmp_path):
    x = torch.tensor([float("nan"), -0.0, 0.0, -1.0, 1.0], device="cuda")
    graph = schedule((x,), [node("v0", "relu", ["arg0"], x.shape, x.dtype)], ["v0"], x.shape, "pointwise")
    result = CompiledProgram(graph, tmp_path)(x)
    torch.testing.assert_close(result, torch.relu(x), equal_nan=True, rtol=0, atol=0)
    assert torch.equal(torch.signbit(result[1:]), torch.signbit(torch.relu(x)[1:]))
