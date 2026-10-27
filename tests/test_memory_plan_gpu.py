"""Small real Triton checks for per-call static buffer reuse (no new fixtures)."""

import json

import torch

from tensor_compiler import clear_compilation_cache, compile_program, make_backend


def _chain(x):
    a = x + 1.0
    b = a * 0.5
    c = torch.relu(b)
    return c + 0.25


def _assert_allocations(program, count):
    plan = program.memory_plan
    assert plan["policy_version"] == "static-buffer-v1"
    assert plan["reuse_buffers"] is program.reuse_buffers
    assert program.planned_allocation_count == plan["planned_allocation_count"] == count
    assert program.last_allocation_count == count
    assert program.planned_allocation_bytes == plan["planned_allocation_bytes"]
    assert sum(slot["bytes"] for slot in plan["slots"]) == program.planned_allocation_bytes
    trace = program.last_allocation_trace
    assert len(trace) == count
    assert len({entry["slot"] for entry in trace}) == count
    assert sum(entry["bytes"] for entry in trace) == program.planned_allocation_bytes
    assert all(set(entry) == {"slot", "value", "bytes"} for entry in trace)
    json.dumps(trace, allow_nan=False)  # Public metadata must not retain Tensors.


def test_four_unit_chain_allocations_and_export(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    expected = _chain(x)
    for reuse, count in ((False, 4), (True, 3)):
        program = compile_program(_chain, (x,), fusion=False, reuse_buffers=reuse,
                                  artifact_root=tmp_path / "cache")
        first_output = program(x)
        torch.testing.assert_close(first_output, expected, rtol=1e-5, atol=1e-6)
        assert program.kernel_count == program.last_launch_count == 4
        assert program.materialized_tensor_count == 4
        assert program.materialized_bytes == 4 * x.numel() * x.element_size()
        _assert_allocations(program, count)
        plan = program.memory_plan
        assert plan["logical_materialized_tensor_count"] == 4
        assert plan["logical_materialized_bytes"] == program.materialized_bytes
        assert plan["reused_tensor_count"] == 4 - count
        assert program.planned_allocation_bytes == count * x.numel() * x.element_size()
        original = json.loads(json.dumps(plan))
        plan["slots"][0]["values"].append("external-mutation")
        plan["value_to_slot"].clear()
        assert program.memory_plan == original
        next_output = program(x)
        torch.testing.assert_close(next_output, expected, rtol=1e-5, atol=1e-6)
        assert next_output.data_ptr() != first_output.data_ptr()
        next_output.fill_(99)
        torch.testing.assert_close(first_output, expected, rtol=1e-5, atol=1e-6)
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
        assert all(unit["files"]["cubin"]["bytes"] > 0 for unit in report["units"])


def test_full_fusion_has_no_fictional_reuse(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    for reuse in (False, True):
        program = compile_program(_chain, (x,), fusion=True, reuse_buffers=reuse,
                                  artifact_root=tmp_path)
        torch.testing.assert_close(program(x), _chain(x), rtol=1e-5, atol=1e-6)
        assert program.kernel_count == program.materialized_tensor_count == 1
        _assert_allocations(program, 1)
        assert program.memory_plan["reused_tensor_count"] == 0


def test_delayed_branch_keeps_early_value_live(tmp_path):
    def branch(x):
        a = x + 1.0
        b = a * 0.5
        c = torch.relu(b)
        return c + a

    x = torch.randn((3, 17), device="cuda")
    program = compile_program(branch, (x,), fusion=False, reuse_buffers=True, artifact_root=tmp_path)
    torch.testing.assert_close(program(x), branch(x), rtol=1e-5, atol=1e-6)
    assert program.kernel_count == 4
    _assert_allocations(program, 4)


def test_visible_aliases_and_previous_call_outputs_are_preserved(tmp_path):
    def aliases(x):
        a = x + 1.0
        b = a * 0.5
        c = torch.relu(b)
        out = c + 0.25
        return x, a, a, out

    x = torch.randn((3, 17), device="cuda")
    saved_input = x.clone()
    program = compile_program(aliases, (x,), fusion=False, reuse_buffers=True, artifact_root=tmp_path)
    direct, first, repeated, distinct = program(x)
    assert direct is x and first is repeated
    assert first.data_ptr() != distinct.data_ptr()
    torch.testing.assert_close((direct, first, repeated, distinct), aliases(x))
    frozen_first, frozen_distinct = first.clone(), distinct.clone()
    second = program(x)
    assert second[1] is second[2]
    assert second[1].data_ptr() != first.data_ptr()
    assert second[3].data_ptr() != distinct.data_ptr()
    second[1].fill_(99)
    second[3].fill_(-99)
    torch.testing.assert_close(first, frozen_first)
    torch.testing.assert_close(distinct, frozen_distinct)
    torch.testing.assert_close(x, saved_input)
    _assert_allocations(program, 4)


def test_zero_unit_identity_has_no_allocations(tmp_path):
    def identity(x):
        return x, x

    x = torch.randn((3, 17), device="cuda")
    program = compile_program(identity, (x,), reuse_buffers=True, artifact_root=tmp_path)
    first, repeated = program(x)
    assert first is x and repeated is x
    assert program.kernel_count == program.last_launch_count == 0
    _assert_allocations(program, 0)
    assert program.memory_plan["values"] == []
    assert program.memory_plan["value_to_slot"] == {}


def test_cache_switch_isolation_disk_hits_and_fullgraph(tmp_path):
    clear_compilation_cache()
    x = torch.randn((3, 17), device="cuda")
    default = compile_program(_chain, (x,), fusion=False, artifact_root=tmp_path)
    off = compile_program(_chain, (x,), fusion=False, reuse_buffers=False, artifact_root=tmp_path)
    on = compile_program(_chain, (x,), fusion=False, reuse_buffers=True, artifact_root=tmp_path)
    assert default is off and off is not on
    assert off.compilation["cache_key"] != on.compilation["cache_key"]
    assert off.artifact_directory != on.artifact_directory
    assert compile_program(_chain, (x,), fusion=False, reuse_buffers=True, artifact_root=tmp_path) is on
    for program in (off, on):
        identity = program.compilation["identity"]
        assert identity["reuse_buffers"] is program.reuse_buffers
        assert identity["memory_plan_version"] == "static-buffer-v1"
        torch.testing.assert_close(program(x), _chain(x), rtol=1e-5, atol=1e-6)
    clear_compilation_cache()
    for reuse, count in ((False, 4), (True, 3)):
        disk = compile_program(_chain, (x,), fusion=False, reuse_buffers=reuse, artifact_root=tmp_path)
        assert disk.compilation["disk_artifact_reused"]
        torch.testing.assert_close(disk(x), _chain(x), rtol=1e-5, atol=1e-6)
        _assert_allocations(disk, count)
    torch._dynamo.reset()
    backend = make_backend(fusion=False, reuse_buffers=True, artifact_root=tmp_path)
    compiled = torch.compile(_chain, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), _chain(x), rtol=1e-5, atol=1e-6)
    assert backend.compilation_count == 1
    assert backend.programs[0].reuse_buffers is True
    _assert_allocations(backend.programs[0], 3)


def test_nondefault_stream_and_cuda_graph_input_updates(tmp_path):
    x = torch.randn((3, 17), device="cuda")
    program = compile_program(_chain, (x,), fusion=False, reuse_buffers=True, artifact_root=tmp_path)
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


def test_noncontiguous_triton_input_keeps_its_contract(tmp_path):
    x = torch.randn((6, 34), device="cuda")[::2, ::2]
    assert not x.is_contiguous()
    program = compile_program(_chain, (x,), fusion=False, reuse_buffers=True, artifact_root=tmp_path)
    torch.testing.assert_close(program(x), _chain(x), rtol=1e-5, atol=1e-6)
    _assert_allocations(program, 3)


def test_small_gemm_chain_reuses_non_pointwise_storage(tmp_path):
    def gemm_chain(x, weight):
        a = x @ weight
        b = a + 0.125
        c = torch.relu(b)
        return c * 0.5

    inputs = tuple(torch.randn(shape, device="cuda", dtype=torch.float16) * 0.1
                   for shape in ((7, 17), (17, 13)))
    expected = gemm_chain(*inputs)
    for reuse, count in ((False, 4), (True, 3)):
        program = compile_program(gemm_chain, inputs, fusion=False, reuse_buffers=reuse, artifact_root=tmp_path)
        torch.testing.assert_close(program(*inputs), expected, rtol=2e-3, atol=2e-3)
        assert program.kernel_count == 4
        _assert_allocations(program, count)


def test_multioutput_unit_reuses_one_old_slot_on_gpu(tmp_path):
    """Exercise a validated unit boundary directly, not a new MLIR fusion rule."""
    from tensor_compiler.runtime import CompiledProgram

    x, y = (torch.randn((3, 17), device="cuda") for _ in range(2))
    inputs = [{"id": name, "shape": [3, 17], "strides": [17, 1], "dtype": "float32",
               "device": str(x.device), "requires_grad": False} for name in ("x", "y")]
    operations = [("a", "add", ["x", "y"]), ("b", "relu", ["a"]),
                  ("c", "neg", ["b"]), ("d", "add", ["b", "x"]),
                  ("out", "add", ["c", "d"])]
    nodes = [{"id": name, "op": op, "inputs": args, "shape": [3, 17],
              "dtype": "float32", "attrs": {}} for name, op, args in operations]
    groups = [(["a"], ["x", "y"], ["a"]), (["b"], ["a"], ["b"]),
              (["c", "d"], ["b", "x"], ["c", "d"]), (["out"], ["c", "d"], ["out"])]
    units = [{"id": f"u{index}", "kind": "pointwise", "nodes": group,
              "inputs": captured, "outputs": outputs, "domain_shape": [3, 17]}
             for index, (group, captured, outputs) in enumerate(groups)]
    schedule = {"schema_version": 2, "name": "multioutput_reuse", "inputs": inputs,
                "nodes": nodes, "units": units, "outputs": ["out"], "output_kind": "tensor"}
    program = CompiledProgram(schedule, tmp_path, reuse_buffers=True)
    b = torch.relu(x + y)
    expected = -b + (b + x)
    torch.testing.assert_close(program(x, y), expected, rtol=1e-5, atol=1e-6)
    plan = program.memory_plan
    assert plan["value_to_slot"]["a"] == plan["value_to_slot"]["c"]
    assert plan["value_to_slot"]["c"] != plan["value_to_slot"]["d"]
    assert program.materialized_tensor_count == 5
    _assert_allocations(program, 4)
