"""RMSNorm/SiLU/FFN must travel through both real compiler backends."""

import pytest
import torch
import torch.nn.functional as functional

from tensor_compiler import CompileError, compile_program, make_backend
from tensor_compiler.workloads import ffn, rms_norm_workload, swiglu


DTYPES = (torch.float16, torch.bfloat16)


def tolerance(dtype):
    value = 2e-3 if dtype == torch.float16 else 2e-2
    return {"rtol": value, "atol": value}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1,), (3, 257), (2, 3, 65)])
@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test_norm_shapes_eps_and_shared_schedule(dtype, shape, eps, tmp_path):
    def fn(x, weight):
        return functional.rms_norm(x, (shape[-1],), weight, eps)

    torch.manual_seed(2027)
    inputs = (torch.randn(shape, device="cuda", dtype=dtype) * 0.1,
              torch.randn((shape[-1],), device="cuda", dtype=dtype))
    expected = fn(*inputs)
    programs = [compile_program(fn, inputs, backend_target=target, artifact_root=tmp_path)
                for target in ("triton", "tilelang")]
    assert programs[0].schedule == programs[1].schedule
    for program in programs:
        assert program.schedule["units"][0]["kind"] == "rms_norm"
        torch.testing.assert_close(program(*inputs), expected, **tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [0.0, 1e-4])
def test_norm_zero_and_small_variance(dtype, value, tmp_path):
    x = torch.full((3, 257), value, device="cuda", dtype=dtype)
    weight = torch.linspace(0.3, 1.4, 257, device="cuda").to(dtype)
    expected = rms_norm_workload(x, weight)
    for target in ("triton", "tilelang"):
        program = compile_program(rms_norm_workload, (x, weight), backend_target=target, artifact_root=tmp_path)
        torch.testing.assert_close(program(x, weight), expected, **tolerance(dtype))
        assert torch.isfinite(program(x, weight)).all().item()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fusion", [False, True])
def test_swiglu_fp32_silu_then_original_node_cast(dtype, fusion, tmp_path):
    gate = torch.linspace(-8, 8, 3 * 257, device="cuda").reshape(3, 257).to(dtype)
    up = torch.randn_like(gate)
    expected = swiglu(gate, up)
    for target in ("triton", "tilelang"):
        program = compile_program(swiglu, (gate, up), backend_target=target, fusion=fusion, artifact_root=tmp_path)
        torch.testing.assert_close(program(gate, up), expected, **tolerance(dtype))
        assert program.kernel_count == (1 if fusion else 2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("seed", [4321, 5432])
def test_full_ffn_both_backends_and_dynamo(dtype, fusion, seed, tmp_path):
    torch.manual_seed(seed)
    shapes = ((3, 17), (17,), (17, 31), (17, 31), (31, 17))
    inputs = tuple(torch.randn(shape, device="cuda", dtype=dtype) * 0.1 for shape in shapes)
    expected = ffn(*inputs)
    schedules = []
    for target in ("triton", "tilelang"):
        program = compile_program(ffn, inputs, backend_target=target, fusion=fusion, artifact_root=tmp_path)
        torch.testing.assert_close(program(*inputs), expected, **tolerance(dtype))
        assert any(u["kind"] == "rms_norm" for u in program.schedule["units"])
        schedules.append(program.schedule)
        backend = make_backend(backend_target=target, fusion=fusion, artifact_root=tmp_path / "dynamo")
        torch._dynamo.reset()
        compiled = torch.compile(ffn, backend=backend, fullgraph=True, dynamic=False)
        with torch.no_grad():
            torch.testing.assert_close(compiled(*inputs), expected, **tolerance(dtype))
        assert backend.programs and all(p.backend_target == target for p in backend.programs)
    assert schedules[0] == schedules[1]


def test_tilelang_norm_rejects_noncanonical_weight_without_copy(tmp_path):
    x = torch.randn((3, 17), device="cuda", dtype=torch.float16)
    weight = torch.randn(34, device="cuda", dtype=torch.float16)[::2]
    with pytest.raises(CompileError, match="stride|contiguous|layout"):
        compile_program(rms_norm_workload, (x, weight), backend_target="tilelang", artifact_root=tmp_path)
