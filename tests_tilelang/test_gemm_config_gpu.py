"""Real dual-backend GEMM preset correctness; no performance sampling or skips."""

import math

import pytest
import torch

from tensor_compiler import clear_compilation_cache, compile_program
from tensor_compiler.gemm_schedule import GEMM_PRESETS
from tensor_compiler.workloads import ffn, matmul_relu, tiny_mlp

TARGETS = ("triton", "tilelang")
PRESETS = (*GEMM_PRESETS, "shape")
DTYPES = (torch.float16, torch.bfloat16)


def tolerances(dtype):
    value = 2e-3 if dtype == torch.float16 else 2e-2
    return {"rtol": value, "atol": value}


def tensors(shapes, dtype):
    return tuple(torch.randn(shape, device="cuda", dtype=dtype) * 0.1 for shape in shapes)


def assert_plan_matches_launch(program):
    decisions = program.compilation["gemm_plan"]["decisions"]
    by_unit = {d["unit_id"]: d for d in decisions}
    for unit in program.units:
        if unit.unit["kind"] != "matmul":
            assert unit.gemm_decision is None
            continue
        decision = by_unit[unit.unit["id"]]
        assert decision == unit.gemm_decision
        assert unit.grid == (math.ceil(decision["M"] / decision["BM"]),
                             math.ceil(decision["N"] / decision["BN"]))
        assert all(unit.launch_options[key] == decision[key]
                   for key in ("BM", "BN", "BK", "num_stages"))
        key = "num_warps" if program.backend_target == "triton" else "threads"
        assert unit.launch_options[key] == decision[key]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("dims", [(1, 17, 7), (64, 96, 64), (37, 65, 73), (64, 256, 256)])
def test_presets_small_aligned_tail_and_shape_branches(tmp_path, target, dtype, preset, dims):
    m, k, n = dims
    inputs = tensors(((m, k), (k, n), (n,)), dtype)
    program = compile_program(matmul_relu, inputs, backend_target=target,
                              backend_options={"gemm_config": preset}, artifact_root=tmp_path)
    actual = program(*inputs)
    torch.testing.assert_close(actual, matmul_relu(*inputs), **tolerances(dtype))
    assert_plan_matches_launch(program)
    assert program.compilation["eager_fallback"] is False


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype,large", [(torch.float16, 2048.0), (torch.bfloat16, 256.0)])
@pytest.mark.parametrize("preset", PRESETS)
def test_all_presets_round_gemm_before_bias(tmp_path, target, dtype, large, preset):
    inputs = (torch.ones((1, 2), device="cuda", dtype=dtype),
              torch.tensor([[large], [1.0]], device="cuda", dtype=dtype),
              torch.tensor([-large], device="cuda", dtype=dtype))
    program = compile_program(matmul_relu, inputs, backend_target=target,
                              backend_options={"gemm_config": preset}, artifact_root=tmp_path)
    assert matmul_relu(*inputs).item() == 0
    torch.testing.assert_close(program(*inputs), matmul_relu(*inputs), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("preset", PRESETS)
def test_triton_noncontiguous_inputs_preserved(tmp_path, dtype, preset):
    inputs = (torch.randn((97, 37), device="cuda", dtype=dtype).t() * 0.1,
              torch.randn((129, 97), device="cuda", dtype=dtype).t() * 0.1,
              torch.randn(258, device="cuda", dtype=dtype)[::2] * 0.1)
    assert not inputs[0].is_contiguous() and not inputs[1].is_contiguous()
    program = compile_program(matmul_relu, inputs, backend_options={"gemm_config": preset}, artifact_root=tmp_path)
    torch.testing.assert_close(program(*inputs), matmul_relu(*inputs), **tolerances(dtype))
    assert [v["strides"] for v in program.schedule["inputs"]] == [list(x.stride()) for x in inputs]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("preset", ["legacy", "shape", "deep"])
@pytest.mark.parametrize("operation", ["mlp", "ffn"])
def test_mlp_ffn_and_fusion_selection(tmp_path, target, dtype, preset, operation):
    if operation == "mlp":
        fn = tiny_mlp
        inputs = tensors(((64, 64), (64, 256), (256,), (256, 64), (64,)), dtype)
    else:
        fn = ffn
        inputs = tensors(((64, 64), (64,), (64, 256), (64, 256), (256, 64)), dtype)
    programs = [compile_program(fn, inputs, backend_target=target, fusion=fusion,
                                backend_options={"gemm_config": preset}, artifact_root=tmp_path)
                for fusion in (False, True)]
    expected = fn(*inputs)
    for program in programs:
        torch.testing.assert_close(program(*inputs), expected, **tolerances(dtype))
        assert_plan_matches_launch(program)
    def tiles(program):
        # MLIR fusion can renumber SSA values; compare the original GEMM's
        # static dimensions and selection, not unrelated post-pass SSA names.
        return [(d["M"], d["N"], d["K"], d["effective_preset"], d["BM"], d["BN"], d["BK"])
                for d in program.compilation["gemm_plan"]["decisions"]]
    assert tiles(programs[0]) == tiles(programs[1])


@pytest.mark.parametrize("target", TARGETS)
def test_cache_presets_stages_export_and_graph_updates(tmp_path, target):
    clear_compilation_cache()
    inputs = tensors(((64, 96), (96, 64), (64,)), torch.float16)
    programs = [compile_program(matmul_relu, inputs, backend_target=target,
                                backend_options={"gemm_config": preset}, artifact_root=tmp_path / "cache")
                for preset in PRESETS]
    assert len({p.compilation["cache_key"] for p in programs}) == 5
    assert compile_program(matmul_relu, inputs, backend_target=target, artifact_root=tmp_path / "cache") is programs[0]
    assert compile_program(matmul_relu, inputs, backend_target=target, backend_options={"gemm_config": "legacy"},
                           artifact_root=tmp_path / "cache") is programs[0]
    stage_programs = [compile_program(matmul_relu, inputs, backend_target=target,
                                     backend_options={"gemm_config": "deep", "num_stages": stages},
                                     artifact_root=tmp_path / "cache") for stages in (1, 3)]
    assert len({p.compilation["cache_key"] for p in programs + stage_programs}) == 7
    for program in programs + stage_programs:
        torch.testing.assert_close(program(*inputs), matmul_relu(*inputs), **tolerances(torch.float16))
        assert_plan_matches_launch(program)
    program = programs[-1]
    report = program.export_artifacts(tmp_path / "export")
    assert report["compilation"]["gemm_plan"] == program.compilation["gemm_plan"]
    assert report["units"][0]["gemm_decision"] == program.units[0].gemm_decision
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            program(*inputs)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = program(*inputs)
    graph.replay()
    torch.cuda.synchronize()
    old = output.clone()
    for value in inputs:
        value.fill_(0.2)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, matmul_relu(*inputs), **tolerances(torch.float16))
    assert not torch.equal(old, output)
    clear_compilation_cache()
    disk = compile_program(matmul_relu, inputs, backend_target=target,
                           backend_options={"gemm_config": "shape"}, artifact_root=tmp_path / "cache")
    assert disk.compilation["disk_artifact_reused"]
    assert disk.compilation["gemm_plan"] == program.compilation["gemm_plan"]
