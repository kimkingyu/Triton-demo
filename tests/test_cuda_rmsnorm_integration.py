"""Native GPU fixtures for RMSNorm dispatch through the actual FX/MLIR entry point."""
import importlib.util

import pytest
import torch
import torch.nn.functional as F

from tensor_compiler import make_backend


def model(x, w):
    return F.silu(F.rms_norm(x, (x.shape[-1],), w, 1e-6)) + x


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", [(3, 17), (2, 2, 257)])
@pytest.mark.parametrize("target", ["triton", "tilelang"])
def test_native_fullgraph(dtype, shape, target, tmp_path):
    if target == "tilelang" and importlib.util.find_spec("tilelang") is None:
        pytest.skip("TileLang environment is optional")
    torch._dynamo.reset()
    backend = make_backend(cuda_rmsnorm=True, backend_target=target, reuse_buffers=True, artifact_root=tmp_path)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.manual_seed(17)
        x = torch.randn(shape, device="cuda", dtype=dtype)
        w = torch.randn(shape[-1], device="cuda", dtype=dtype)
        actual = compiled(x, w)
        expected = model(x, w)
    stream.synchronize()
    tol = dict(rtol=2e-3, atol=2e-3) if dtype == torch.float16 else dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual, expected, **tol)
    torch.testing.assert_close(compiled(x * 0, w), model(x * 0, w), **tol)
    assert backend.compilation_count == 1
    program, = backend.programs
    norm, other = program.last_launch_trace
    assert norm["kind"] == "rms_norm" and norm["dispatch_target"] == "cuda_rmsnorm"
    assert norm["fallback_reason"] is None and norm["grid"] == [x.numel() // shape[-1]]
    assert other["dispatch_target"] == target
    assert program.last_allocation_count == program.planned_allocation_count
    exported = program.export_artifacts(tmp_path / "export")["units"][0]
    assert exported["dispatch_target"] == "cuda_rmsnorm"
    assert "extension_binary" in exported["files"]


@pytest.mark.parametrize("mode", ["dtype", "noncontiguous"])
@pytest.mark.parametrize("target", ["triton", "tilelang"])
def test_unsupported_norm_uses_selected_backend(mode, target, monkeypatch, tmp_path):
    if target == "tilelang" and importlib.util.find_spec("tilelang") is None:
        pytest.skip("TileLang environment is optional")
    from tensor_compiler import cuda_rmsnorm

    def unexpected():
        pytest.fail("ineligible input tried to build or launch native CUDA")
    monkeypatch.setattr(cuda_rmsnorm, "_load_extension", unexpected)
    torch._dynamo.reset()
    dtype = torch.bfloat16 if mode == "dtype" else torch.float32
    x = torch.randn(3, 17 if mode == "dtype" else 34, device="cuda", dtype=dtype)
    w = torch.randn(x.shape[-1], device="cuda", dtype=dtype)
    if mode == "noncontiguous":
        x, w = x[:, ::2], w[::2]
    backend = make_backend(cuda_rmsnorm=True, backend_target=target, artifact_root=tmp_path)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(x, w), model(x, w), rtol=2e-2, atol=2e-2)
    program = backend.programs[0]
    norm = program.last_launch_trace[0]
    effective_target = "triton" if mode == "noncontiguous" else target
    expected_fallback = "tilelang_requires_contiguous_inputs" if target != effective_target else None
    assert norm["kind"] == "rms_norm" and norm["dispatch_target"] == effective_target
    assert norm["fallback_reason"] == mode
    assert program.compilation["requested_backend_target"] == target
    assert program.compilation["backend_fallback"] == expected_fallback



def test_same_callable_layout_roundtrip(tmp_path):
    """Dynamo can recompile for a stride change; log both compiled programs."""
    torch._dynamo.reset()
    x = torch.randn(3, 17, device="cuda")
    strided = torch.randn(3, 34, device="cuda")[:, ::2]
    w = torch.randn(17, device="cuda")
    backend = make_backend(cuda_rmsnorm=True, backend_target="triton", artifact_root=tmp_path)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    trace = []
    for inputs in (x, strided, x):
        before = {id(p): p.call_count for p in backend.programs}
        torch.testing.assert_close(compiled(inputs, w), model(inputs, w), rtol=1e-5, atol=1e-6)
        [used] = [p for p in backend.programs if p.call_count > before.get(id(p), 0)]
        trace.append((used, used.last_launch_trace[0]["dispatch_target"]))
    assert [target for _, target in trace] == ["cuda_rmsnorm", "triton", "cuda_rmsnorm"]
    assert backend.compilation_count == 2
    assert trace[0][0] is trace[2][0] and trace[0][0] is not trace[1][0]
