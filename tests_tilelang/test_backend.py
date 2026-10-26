"""End-to-end backend parity, execution provenance and observable contracts."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from tensor_compiler import CompileError, GuardError, clear_compilation_cache, compile_program, make_backend
from tensor_compiler.workloads import matmul_relu, residual_relu, softmax_decomposed, tiny_mlp


DTYPES = (torch.float16, torch.bfloat16)


def tol(dtype):
    value = 2e-3 if dtype == torch.float16 else 2e-2
    return {"atol": value, "rtol": value}


def inputs_for(shapes, dtype):
    return tuple(torch.randn(shape, device="cuda", dtype=dtype) * 0.1 for shape in shapes)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("dims", [(32, 32, 32), (37, 257, 193), (1, 17, 7)])
def test_common_schedule_gemm(dtype, fusion, dims, tmp_path):
    m, k, n = dims
    inputs = inputs_for(((m, k), (k, n), (n,)), dtype)
    expected = matmul_relu(*inputs)
    programs = [compile_program(matmul_relu, inputs, backend_target=target, fusion=fusion,
                                artifact_root=tmp_path) for target in ("triton", "tilelang")]
    assert programs[0].schedule == programs[1].schedule
    assert programs[0].kernel_count == programs[1].kernel_count == (1 if fusion else 3)
    for program in programs:
        torch.testing.assert_close(program(*inputs), expected, **tol(dtype))
        assert program.last_launch_count == program.kernel_count
        assert all(row["backend_target"] == program.backend_target for row in program.last_launch_trace)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fusion", [False, True])
def test_tiny_mlp_and_fullgraph_backend(dtype, fusion, tmp_path):
    inputs = inputs_for(((7, 17), (17, 31), (31,), (31, 13), (13,)), dtype)
    expected = tiny_mlp(*inputs)
    backend = make_backend(backend_target="tilelang", fusion=fusion, artifact_root=tmp_path)
    torch._dynamo.reset()
    compiled = torch.compile(tiny_mlp, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        torch.testing.assert_close(compiled(*inputs), expected, **tol(dtype))
    assert backend.programs and backend.programs[0].kernel_count == (2 if fusion else 6)
    assert all(p.backend_target == "tilelang" for p in backend.programs)


@pytest.mark.parametrize("dtype,large", [(torch.float16, 2048.0), (torch.bfloat16, 256.0)])
def test_per_node_pointwise_rounding(dtype, large, tmp_path):
    def fn(x, y, z):
        return torch.relu((x + y) + z)

    inputs = tuple(torch.full((3, 17), v, device="cuda", dtype=dtype) for v in (large, 1.0, -large))
    expected = fn(*inputs)
    assert torch.count_nonzero(expected).item() == 0
    for target in ("triton", "tilelang"):
        program = compile_program(fn, inputs, backend_target=target, artifact_root=tmp_path)
        torch.testing.assert_close(program(*inputs), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype,large", [(torch.float16, 2048.0), (torch.bfloat16, 256.0)])
def test_gemm_rounds_before_bias(dtype, large, tmp_path):
    inputs = (torch.ones((1, 2), device="cuda", dtype=dtype),
              torch.tensor([[large], [1.0]], device="cuda", dtype=dtype),
              torch.tensor([-large], device="cuda", dtype=dtype))
    expected = matmul_relu(*inputs)
    assert expected.item() == 0
    for target in ("triton", "tilelang"):
        program = compile_program(matmul_relu, inputs, backend_target=target, artifact_root=tmp_path)
        torch.testing.assert_close(program(*inputs), expected, atol=0, rtol=0)


def test_caches_are_backend_and_option_specific(tmp_path):
    clear_compilation_cache()
    inputs = inputs_for(((7, 17), (17, 13), (13,)), torch.float16)
    specs = [("triton", 1), ("triton", 2), ("tilelang", 1), ("tilelang", 2)]
    programs = [compile_program(matmul_relu, inputs, backend_target=t, backend_options={"num_stages": s},
                                artifact_root=tmp_path) for t, s in specs]
    assert len({p.compilation["cache_key"] for p in programs}) == 4
    assert len({p.compilation["artifact_directory"] for p in programs}) == 4
    for p, (target, stages) in zip(programs, specs, strict=True):
        replacement = tuple(torch.randn_like(x) * 0.1 for x in inputs)
        reused = compile_program(matmul_relu, replacement, backend_target=target,
                                 backend_options={"num_stages": stages}, artifact_root=tmp_path)
        assert reused is p
        torch.testing.assert_close(reused(*replacement), matmul_relu(*replacement), **tol(torch.float16))
    clear_compilation_cache()
    disk = compile_program(matmul_relu, inputs, backend_target="tilelang", artifact_root=tmp_path)
    assert disk.compilation["disk_artifact_reused"]


def test_runtime_guards_and_no_layout_copy(tmp_path):
    inputs = inputs_for(((3, 17), (3, 17), (17,)), torch.float16)
    program = compile_program(residual_relu, inputs, backend_target="tilelang", artifact_root=tmp_path)
    with pytest.raises(GuardError):
        program(*(x.float() for x in inputs))
    with pytest.raises(GuardError):
        program(*(x.cpu() for x in inputs))
    noncanonical = torch.randn((17, 3), device="cuda", dtype=torch.float16).t()
    with pytest.raises(CompileError, match="stride|contiguous|layout"):
        compile_program(residual_relu, (noncanonical, inputs[1], inputs[2]), backend_target="tilelang",
                        artifact_root=tmp_path)
    with pytest.raises(CompileError):
        compile_program(softmax_decomposed, (inputs[0],), backend_target="tilelang", artifact_root=tmp_path)


def test_visible_aliases_and_fresh_output_allocation(tmp_path):
    def fn(x, y):
        first = x + y
        second = x + y
        return x, first, first, second

    inputs = inputs_for(((3, 17), (3, 17)), torch.float16)
    program = compile_program(fn, inputs, backend_target="tilelang", artifact_root=tmp_path)
    direct, first, repeated, distinct = program(*inputs)
    assert direct is inputs[0] and repeated is first and first.data_ptr() != distinct.data_ptr()
    torch.testing.assert_close(first, distinct)
    frozen = first.clone()
    outputs2 = program(*inputs)
    outputs2[1].fill_(99)
    torch.testing.assert_close(first, frozen)


def test_current_stream_and_graph_input_updates(tmp_path):
    inputs = inputs_for(((7, 17), (17, 13), (13,)), torch.float16)
    program = compile_program(matmul_relu, inputs, backend_target="tilelang", artifact_root=tmp_path)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            actual = program(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(actual, matmul_relu(*inputs), **tol(torch.float16))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = program(*inputs)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, matmul_relu(*inputs), **tol(torch.float16))
    for value in inputs:
        value.fill_(0.2)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, matmul_relu(*inputs), **tol(torch.float16))


def test_export_records_real_backend_and_artifact_hashes(tmp_path):
    inputs = inputs_for(((7, 17), (17, 13), (13,)), torch.float16)
    for target in ("triton", "tilelang"):
        program = compile_program(matmul_relu, inputs, backend_target=target, artifact_root=tmp_path / "cache")
        program(*inputs)
        report = program.export_artifacts(tmp_path / target)
        assert report["backend_target"] == target
        assert report["compilation"]["eager_fallback"] is False
        for unit in report["units"]:
            assert unit["backend_target"] == target
            assert "source" in unit["files"]
            assert len(unit["files"]) > 1
            for artifact in unit["files"].values():
                content = Path(artifact["path"]).read_bytes()
                assert artifact["sha256"] == hashlib.sha256(content).hexdigest()
                assert artifact["bytes"] == len(content)
        stored = json.loads((tmp_path / target / "compiled_artifacts.json").read_text())
        assert stored["backend_target"] == target


def test_original_graph_forward_is_not_a_runtime_fallback(tmp_path):
    inputs = inputs_for(((7, 17), (17, 13), (13,)), torch.float16)
    expected = matmul_relu(*inputs)
    graph = torch.fx.symbolic_trace(matmul_relu)

    def forbidden(*args):
        raise AssertionError("gm.forward must not be executed")

    graph.forward = forbidden
    program = compile_program(graph, inputs, backend_target="tilelang", artifact_root=tmp_path)
    torch.testing.assert_close(program(*inputs), expected, **tol(torch.float16))
