"""Bounded TileLang execution checks for opt-in, call-local buffer planning."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from tensor_compiler import CompileError, clear_compilation_cache, compile_program, make_backend


def _chain(x):
    a = x + 1.0
    b = a * 0.5
    c = torch.relu(b)
    return c + 0.25


def _compile(fn, inputs, root, **options):
    return compile_program(fn, inputs, backend_target="tilelang", artifact_root=root, **options)


def _assert_allocations(program, count):
    plan = program.memory_plan
    assert program.backend_target == "tilelang"
    assert plan["policy_version"] == "static-buffer-v1"
    assert plan["reuse_buffers"] is program.reuse_buffers
    assert program.last_allocation_count == program.planned_allocation_count == count
    assert plan["planned_allocation_count"] == count
    assert program.planned_allocation_bytes == plan["planned_allocation_bytes"]
    assert sum(slot["bytes"] for slot in plan["slots"]) == program.planned_allocation_bytes
    trace = program.last_allocation_trace
    assert len(trace) == len({entry["slot"] for entry in trace}) == count
    assert sum(entry["bytes"] for entry in trace) == program.planned_allocation_bytes
    assert all(set(entry) == {"slot", "value", "bytes"} for entry in trace)
    json.dumps(trace, allow_nan=False)


def test_four_unit_chain_allocations_and_real_artifacts(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    for reuse, count in ((False, 4), (True, 3)):
        program = _compile(_chain, (x,), tmp_path / "cache", fusion=False, reuse_buffers=reuse)
        first_output = program(x)
        torch.testing.assert_close(first_output, _chain(x), rtol=1e-5, atol=1e-6)
        assert program.kernel_count == program.last_launch_count == program.materialized_tensor_count == 4
        _assert_allocations(program, count)
        assert program.planned_allocation_bytes == count * x.numel() * x.element_size()
        original = program.memory_plan
        assert original["reused_tensor_count"] == 4 - count
        assert original["logical_materialized_tensor_count"] == 4
        assert original["logical_materialized_bytes"] == program.materialized_bytes
        public = program.memory_plan
        public["slots"][0]["values"].clear()
        public["value_to_slot"].clear()
        assert program.memory_plan == original
        next_output = program(x)
        torch.testing.assert_close(next_output, _chain(x), rtol=1e-5, atol=1e-6)
        assert next_output.data_ptr() != first_output.data_ptr()
        next_output.fill_(99)
        torch.testing.assert_close(first_output, _chain(x), rtol=1e-5, atol=1e-6)
        _assert_allocations(program, count)
        destination = tmp_path / ("reuse_on" if reuse else "reuse_off")
        report = program.export_artifacts(destination)
        assert report["memory_plan"] == original
        assert report["last_runtime_allocation_count"] == count
        assert report["materialized_tensor_count"] == 4
        assert report["logical_materialized_bytes"] == program.materialized_bytes
        assert json.loads((destination / "memory_plan.json").read_text(encoding="utf-8")) == original
        stored = json.loads((destination / "compiled_artifacts.json").read_text(encoding="utf-8"))
        assert stored["memory_plan"] == original
        assert stored["last_runtime_allocation_count"] == count
        for unit in report["units"]:
            assert unit["backend_target"] == "tilelang"
            assert "source" in unit["files"] and len(unit["files"]) > 1
            for artifact in unit["files"].values():
                content = Path(artifact["path"]).read_bytes()
                assert len(content) == artifact["bytes"]
                assert hashlib.sha256(content).hexdigest() == artifact["sha256"]


def test_full_fusion_does_not_invent_saved_buffers(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    for reuse in (False, True):
        program = _compile(_chain, (x,), tmp_path, fusion=True, reuse_buffers=reuse)
        torch.testing.assert_close(program(x), _chain(x), rtol=1e-5, atol=1e-6)
        assert program.kernel_count == program.materialized_tensor_count == 1
        _assert_allocations(program, 1)
        assert program.memory_plan["reused_tensor_count"] == 0


def test_delayed_branch_prevents_early_slot_reuse(tmp_path):
    def branch(x):
        a = x + 1.0
        b = a * 0.5
        c = torch.relu(b)
        return c + a

    x = torch.randn((3, 17), device="cuda")
    program = _compile(branch, (x,), tmp_path, fusion=False, reuse_buffers=True)
    torch.testing.assert_close(program(x), branch(x), rtol=1e-5, atol=1e-6)
    assert program.kernel_count == 4
    _assert_allocations(program, 4)


def test_aliases_pinned_outputs_and_cross_call_freshness(tmp_path):
    def aliases(x):
        a = x + 1.0
        b = a * 0.5
        c = torch.relu(b)
        return x, a, a, c + 0.25

    x = torch.randn((3, 17), device="cuda")
    frozen_input = x.clone()
    program = _compile(aliases, (x,), tmp_path, fusion=False, reuse_buffers=True)
    direct, first, repeated, distinct = program(x)
    assert direct is x and repeated is first
    assert first.data_ptr() != distinct.data_ptr()
    torch.testing.assert_close((direct, first, repeated, distinct), aliases(x))
    frozen_first, frozen_distinct = first.clone(), distinct.clone()
    fresh = program(x)
    assert fresh[1] is fresh[2]
    assert fresh[1].data_ptr() != first.data_ptr()
    assert fresh[3].data_ptr() != distinct.data_ptr()
    fresh[1].fill_(99)
    fresh[3].fill_(-99)
    torch.testing.assert_close(first, frozen_first)
    torch.testing.assert_close(distinct, frozen_distinct)
    torch.testing.assert_close(x, frozen_input)
    _assert_allocations(program, 4)


def test_identity_has_zero_units_and_allocations(tmp_path):
    def identity(x):
        return x, x

    x = torch.randn((3, 17), device="cuda")
    program = _compile(identity, (x,), tmp_path, reuse_buffers=True)
    first, repeated = program(x)
    assert first is x and repeated is x
    assert program.kernel_count == program.last_launch_count == 0
    _assert_allocations(program, 0)
    assert program.memory_plan["values"] == []
    assert program.memory_plan["value_to_slot"] == {}


def test_reuse_cache_identity_disk_reload_and_fullgraph(tmp_path):
    clear_compilation_cache()
    x = torch.randn((3, 17), device="cuda")
    default = _compile(_chain, (x,), tmp_path, fusion=False)
    off = _compile(_chain, (x,), tmp_path, fusion=False, reuse_buffers=False)
    on = _compile(_chain, (x,), tmp_path, fusion=False, reuse_buffers=True)
    assert default is off and on is not off
    assert on.compilation["cache_key"] != off.compilation["cache_key"]
    assert on.artifact_directory != off.artifact_directory
    assert _compile(_chain, (x,), tmp_path, fusion=False, reuse_buffers=True) is on
    for program in (off, on):
        assert program.compilation["identity"]["reuse_buffers"] is program.reuse_buffers
        assert program.compilation["identity"]["memory_plan_version"] == "static-buffer-v1"
        torch.testing.assert_close(program(x), _chain(x), rtol=1e-5, atol=1e-6)
    clear_compilation_cache()
    for reuse, count in ((False, 4), (True, 3)):
        disk = _compile(_chain, (x,), tmp_path, fusion=False, reuse_buffers=reuse)
        assert disk.compilation["disk_artifact_reused"]
        torch.testing.assert_close(disk(x), _chain(x), rtol=1e-5, atol=1e-6)
        _assert_allocations(disk, count)
    torch._dynamo.reset()
    backend = make_backend(backend_target="tilelang", fusion=False, reuse_buffers=True, artifact_root=tmp_path)
    compiled = torch.compile(_chain, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), _chain(x), rtol=1e-5, atol=1e-6)
    assert backend.compilation_count == 1
    assert backend.programs[0].reuse_buffers is True
    _assert_allocations(backend.programs[0], 3)


def test_nondefault_stream_and_graph_replay_observe_updated_input(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    program = _compile(_chain, (x,), tmp_path, fusion=False, reuse_buffers=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            actual = program(x)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(actual, _chain(x), rtol=1e-5, atol=1e-6)
    _assert_allocations(program, 3)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = program(x)
    _assert_allocations(program, 3)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, _chain(x), rtol=1e-5, atol=1e-6)
    x.fill_(3.0)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, _chain(x), rtol=1e-5, atol=1e-6)


def test_noncontiguous_input_is_rejected_without_copy(tmp_path):
    x = torch.randn((6, 34), device="cuda")[::2, ::2]
    assert not x.is_contiguous()
    with pytest.raises(CompileError, match="stride|contiguous|layout"):
        _compile(_chain, (x,), tmp_path, fusion=False, reuse_buffers=True)


def test_small_gemm_chain_uses_same_memory_policy(tmp_path):
    def gemm_chain(x, weight):
        a = x @ weight
        b = a + 0.125
        c = torch.relu(b)
        return c * 0.5

    inputs = tuple(torch.randn(shape, device="cuda", dtype=torch.float16) * 0.1
                   for shape in ((7, 17), (17, 13)))
    expected = gemm_chain(*inputs)
    for reuse, count in ((False, 4), (True, 3)):
        program = _compile(gemm_chain, inputs, tmp_path, fusion=False, reuse_buffers=reuse)
        torch.testing.assert_close(program(*inputs), expected, rtol=2e-3, atol=2e-3)
        assert program.kernel_count == 4
        _assert_allocations(program, count)
