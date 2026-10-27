"""CPU-only instrumentation tests; mocks do not validate real CUDA guards."""

import copy
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensor_compiler import CompileError, compile_program, make_backend
import tensor_compiler.runtime as runtime


def chain_schedule():
    specs = [{"id": name, "shape": [4, 8], "strides": [8, 1],
              "dtype": "float32", "device": "cuda:0", "requires_grad": False}
             for name in ("x", "y")]
    nodes = []
    units = []
    for index, (name, op, inputs) in enumerate([
        ("a", "add", ["x", "y"]), ("b", "relu", ["a"]),
        ("c", "neg", ["b"]), ("out", "relu", ["c"]),
    ]):
        nodes.append({"id": name, "op": op, "inputs": inputs, "shape": [4, 8],
                      "dtype": "float32", "attrs": {}})
        units.append({"id": f"u{index}", "kind": "pointwise", "nodes": [name],
                      "inputs": inputs, "outputs": [name], "domain_shape": [4, 8]})
    return {"schema_version": 2, "name": "memory_runtime_chain", "inputs": specs,
            "nodes": nodes, "units": units, "outputs": ["out"], "output_kind": "tensor"}


class FakeExecution:
    def __init__(self, corrupt=None):
        self.calls = []
        self.corrupt = corrupt

    def load(self, schedule, unit, directory):
        constants = {node["id"] for node in schedule["nodes"] if node["op"] == "constant"}
        generated = SimpleNamespace(
            unit=copy.deepcopy(unit),
            tensor_inputs=[name for name in unit["inputs"] if name not in constants],
            output_ids=list(unit["outputs"]), grid=(1,), gemm_decision=None,
            launch_options={}, source_path=Path(directory) / "fake.py", last_compiled=None,
        )
        if self.corrupt and unit["id"] == "u0":
            self.corrupt(generated)
        return generated

    def launch(self, unit, arguments, outputs):
        assert not ({id(value) for value in arguments} & {id(value) for value in outputs})
        assert len({id(value) for value in outputs}) == len(outputs)
        self.calls.append((unit.unit["id"], tuple(arguments), tuple(outputs)))
        unit.last_compiled = "CPU test double, not a GPU artifact"

    def export(self, unit, directory):
        return {"files": {}, "scope": "CPU test double only"}


def mocked_program(monkeypatch, tmp_path, *, reuse_buffers=True, schedule=None, corrupt=None):
    execution = FakeExecution(corrupt)
    allocations = []

    def empty(shape, *, dtype, device):
        value = SimpleNamespace(shape=tuple(shape), dtype=dtype, device=device,
                                serial=len(allocations))
        allocations.append(value)
        return value

    monkeypatch.setattr(runtime, "execution_backend", lambda *args: execution)
    monkeypatch.setattr(runtime.torch, "empty", empty)
    monkeypatch.setattr(runtime.torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(runtime.CompiledProgram, "_guard", lambda self, inputs: None)
    program = runtime.CompiledProgram(chain_schedule() if schedule is None else schedule,
                                      tmp_path, reuse_buffers=reuse_buffers)
    inputs = tuple(SimpleNamespace(device="cuda:0") for _ in program.schedule["inputs"])
    return program, execution, allocations, inputs


@pytest.mark.parametrize("enabled,expected", [(False, 4), (True, 3)])
def test_runtime_really_reuses_only_safe_slots(monkeypatch, tmp_path, enabled, expected):
    program, execution, allocations, inputs = mocked_program(
        monkeypatch, tmp_path, reuse_buffers=enabled)
    output = program(*inputs)
    assert len(allocations) == program.last_allocation_count == expected
    assert program.planned_allocation_count == expected
    assert program.planned_allocation_bytes == expected * 4 * 8 * 4
    assert program.materialized_tensor_count == 4
    assert program.materialized_bytes == 4 * 4 * 8 * 4
    assert program.last_launch_count == 4
    first, second, third, last = [call[2][0] for call in execution.calls]
    assert (first is third) is enabled
    assert first is not second and second is not third
    assert output is last and all(last is not value for value in (first, second, third))
    assert len(program.last_allocation_trace) == expected
    assert sum(item["bytes"] for item in program.last_allocation_trace) == program.planned_allocation_bytes


def test_runtime_allocations_are_call_local(monkeypatch, tmp_path):
    program, execution, allocations, inputs = mocked_program(monkeypatch, tmp_path)
    first = program(*inputs)
    first_slots = tuple(allocations)
    second = program(*inputs)
    assert first is not second and len(allocations) == 6
    assert not {id(value) for value in first_slots} & {id(value) for value in allocations[3:]}
    assert program.last_allocation_count == 3 and len(program.last_allocation_trace) == 3
    assert len(execution.calls) == 8 and program.call_count == 2
    assert "slot_tensors" not in program.__dict__


def test_public_metadata_does_not_change_execution_or_export(monkeypatch, tmp_path):
    program, _, _, inputs = mocked_program(monkeypatch, tmp_path)
    original = program.memory_plan
    exposed = program.memory_plan
    exposed["slots"].clear()
    exposed["value_to_slot"]["c"] = "bad_slot"
    program.compilation["memory_plan"]["slots"].clear()
    program.schedule["outputs"] = ["x"]
    program.schedule["inputs"][0]["shape"] = [999]
    program.value_types.clear()
    actual = program(*inputs)
    assert actual is not inputs[0] and program.last_allocation_count == 3
    assert program.memory_plan == original
    exported = program.export_artifacts(tmp_path / "export")
    assert exported["memory_plan"] == original
    assert exported["last_runtime_allocation_count"] == 3
    plan_path = tmp_path / "export" / "memory_plan.json"
    assert json.loads(plan_path.read_text()) == original
    assert exported["memory_plan_file"]["sha256"] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
    assert json.loads((tmp_path / "export" / "schedule.json").read_text())["outputs"] == ["out"]


@pytest.mark.parametrize("outputs,kind", [(["x"], "tensor"), (["x", "y", "x"], "tuple")])
def test_identity_has_no_allocations(monkeypatch, tmp_path, outputs, kind):
    schedule = chain_schedule()
    schedule.update(nodes=[], units=[], outputs=outputs, output_kind=kind)
    program, execution, allocations, inputs = mocked_program(monkeypatch, tmp_path, schedule=schedule)
    actual = program(*inputs)
    if kind == "tensor":
        assert actual is inputs[0]
    else:
        assert actual[0] is actual[2] is inputs[0] and actual[1] is inputs[1]
    assert not execution.calls and not allocations
    assert program.planned_allocation_count == program.last_allocation_count == 0


def test_early_final_and_repeated_outputs_stay_pinned(monkeypatch, tmp_path):
    schedule = chain_schedule()
    schedule.update(outputs=["x", "a", "a", "out"], output_kind="tuple")
    program, execution, allocations, inputs = mocked_program(monkeypatch, tmp_path, schedule=schedule)
    actual = program(*inputs)
    assert actual[0] is inputs[0]
    assert actual[1] is actual[2] is execution.calls[0][2][0]
    assert actual[3] is not actual[1]
    assert len(allocations) == 4


CORRUPTIONS = [
    lambda unit: setattr(unit, "tensor_inputs", []),
    lambda unit: setattr(unit, "tensor_inputs", ["x", "y", "x"]),
    lambda unit: setattr(unit, "tensor_inputs", ["y", "x"]),
    lambda unit: setattr(unit, "tensor_inputs", "xy"),
    lambda unit: setattr(unit, "output_ids", []),
    lambda unit: setattr(unit, "output_ids", ["a", "a"]),
    lambda unit: setattr(unit, "output_ids", ["b"]),
    lambda unit: setattr(unit, "output_ids", "a"),
    lambda unit: unit.unit.update(id="wrong_unit"),
]


@pytest.mark.parametrize("corrupt", CORRUPTIONS)
def test_bad_generated_binding_is_rejected_during_load(monkeypatch, tmp_path, corrupt):
    with pytest.raises(CompileError, match="memory plan"):
        mocked_program(monkeypatch, tmp_path, corrupt=corrupt)


@pytest.mark.parametrize("corrupt", CORRUPTIONS)
def test_changed_generated_binding_is_rejected_before_allocation(monkeypatch, tmp_path, corrupt):
    program, execution, allocations, inputs = mocked_program(monkeypatch, tmp_path)
    corrupt(program.units[0])
    with pytest.raises(CompileError, match="memory plan"):
        program(*inputs)
    assert not allocations and not execution.calls


@pytest.mark.parametrize("change", [lambda units: units.pop(), lambda units: units.reverse()])
def test_changed_unit_sequence_is_rejected(monkeypatch, tmp_path, change):
    program, execution, allocations, inputs = mocked_program(monkeypatch, tmp_path)
    change(program.units)
    with pytest.raises(CompileError, match="memory plan"):
        program(*inputs)
    assert not allocations and not execution.calls


@pytest.mark.parametrize("bad", [None, 0, 1, "true", [], {}])
def test_public_apis_reject_non_boolean_switch_before_compilation(bad):
    with pytest.raises(CompileError, match="reuse_buffers"):
        compile_program(lambda x: x, (), reuse_buffers=bad)
    with pytest.raises(CompileError, match="reuse_buffers"):
        make_backend(reuse_buffers=bad)


def test_same_unit_outputs_reuse_one_old_slot_but_remain_distinct(monkeypatch, tmp_path):
    schedule = chain_schedule()
    schedule["nodes"].insert(3, {"id": "d", "op": "add", "inputs": ["b", "x"],
                                 "shape": [4, 8], "dtype": "float32", "attrs": {}})
    schedule["nodes"][-1].update(op="add", inputs=["c", "d"])
    schedule["units"][2].update(nodes=["c", "d"], inputs=["b", "x"], outputs=["c", "d"])
    schedule["units"][3]["inputs"] = ["c", "d"]
    program, execution, allocations, inputs = mocked_program(monkeypatch, tmp_path, schedule=schedule)
    program(*inputs)
    assert program.materialized_tensor_count == 5
    assert len(allocations) == program.last_allocation_count == 4
    old = execution.calls[0][2][0]
    left, right = execution.calls[2][2]
    assert left is old and right is not old
    assert execution.calls[3][1] == (left, right)


@pytest.mark.parametrize("enabled", [False, True])
def test_program_does_not_retain_temporary_storage(monkeypatch, tmp_path, enabled):
    import gc
    import weakref

    class Storage:
        pass

    program, execution, _, inputs = mocked_program(monkeypatch, tmp_path, reuse_buffers=enabled)
    references = []

    def weak_empty(shape, *, dtype, device):
        storage = Storage()
        references.append(weakref.ref(storage))
        return storage

    def nonretaining_launch(unit, arguments, outputs):
        assert not {id(value) for value in arguments} & {id(value) for value in outputs}
        unit.last_compiled = "CPU test double"

    monkeypatch.setattr(runtime.torch, "empty", weak_empty)
    monkeypatch.setattr(execution, "launch", nonretaining_launch)
    result = program(*inputs)
    gc.collect()
    assert len(references) == (3 if enabled else 4)
    assert sum(reference() is not None for reference in references) == 1
    assert references[-1]() is result
    del result
    gc.collect()
    assert all(reference() is None for reference in references)
