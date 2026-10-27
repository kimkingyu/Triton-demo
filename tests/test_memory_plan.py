"""Pure metadata tests; run this file with --noconftest (no GPU fixture)."""

import copy
import json

import pytest

from tensor_compiler.contract import CompileError, contiguous_strides, validate_schedule
from tensor_compiler.memory_plan import MEMORY_PLAN_VERSION, plan_memory


def tensor(name="x", shape=(2, 4), dtype="float32", device="cuda:0"):
    return {"id": name, "shape": list(shape), "strides": contiguous_strides(shape),
            "dtype": dtype, "device": device, "requires_grad": False}


def node(name, source, *, shape=(2, 4), dtype="float32", op="neg", inputs=None):
    return {"id": name, "op": op, "inputs": [source] if inputs is None else inputs,
            "shape": list(shape), "dtype": dtype, "attrs": {}}


def unit(index, names, captures, outputs=None, shape=(2, 4)):
    return {"id": f"u{index}", "kind": "pointwise", "nodes": names,
            "inputs": captures, "outputs": names if outputs is None else outputs,
            "domain_shape": list(shape)}


def schedule(nodes, units, outputs, *, inputs=None):
    result = {"schema_version": 2, "name": "memory_test",
              "inputs": [tensor()] if inputs is None else inputs,
              "nodes": nodes, "units": units, "outputs": outputs,
              "output_kind": "tensor" if len(outputs) == 1 else "tuple"}
    validate_schedule(result)
    return result


def chain(*, dtype="float32"):
    names, sources = ["a", "b", "c", "out"], ["x", "a", "b", "c"]
    return schedule([node(name, source, dtype=dtype) for name, source in zip(names, sources)],
                    [unit(index, [name], [source]) for index, (name, source) in enumerate(zip(names, sources))],
                    ["out"], inputs=[tensor(dtype=dtype)])


def by_id(plan):
    return {value["id"]: value for value in plan["values"]}


def test_linear_chain_allocations_and_exact_json_contract():
    graph = chain()
    disabled, enabled = plan_memory(graph), plan_memory(graph, reuse_buffers=True)
    assert MEMORY_PLAN_VERSION == "static-buffer-v1"
    assert set(enabled) == {"policy_version", "reuse_buffers", "scope", "slots", "values", "value_to_slot",
                            "logical_materialized_tensor_count", "logical_materialized_bytes",
                            "planned_allocation_count", "planned_allocation_bytes", "reused_tensor_count"}
    assert enabled["policy_version"] == MEMORY_PLAN_VERSION
    assert enabled["reuse_buffers"] is True and disabled["reuse_buffers"] is False
    assert isinstance(enabled["scope"], str) and enabled["scope"]
    assert disabled["planned_allocation_count"] == 4
    assert enabled["planned_allocation_count"] == 3
    assert enabled["logical_materialized_tensor_count"] == disabled["logical_materialized_tensor_count"] == 4
    assert enabled["logical_materialized_bytes"] == disabled["logical_materialized_bytes"] == 128
    assert enabled["planned_allocation_bytes"] == 96
    assert disabled["planned_allocation_bytes"] == 128
    assert enabled["reused_tensor_count"] == 1 and disabled["reused_tensor_count"] == 0
    assert enabled["value_to_slot"] == {"a": "s0", "b": "s1", "c": "s0", "out": "s2"}
    assert enabled["slots"][0] == {"id": "s0", "shape": [2, 4], "dtype": "float32",
                                   "device": "cuda:0", "layout": "contiguous", "values": ["a", "c"],
                                   "pinned_output": False, "bytes": 32}
    assert enabled["slots"][2]["pinned_output"] is True
    assert enabled["values"] == [
        {"id": "a", "slot": "s0", "producer_unit": 0, "last_use_unit": 1, "is_output": False},
        {"id": "b", "slot": "s1", "producer_unit": 1, "last_use_unit": 2, "is_output": False},
        {"id": "c", "slot": "s0", "producer_unit": 2, "last_use_unit": 3, "is_output": False},
        {"id": "out", "slot": "s2", "producer_unit": 3, "last_use_unit": 3, "is_output": True},
    ]
    assert plan_memory(graph, reuse_buffers=False) == disabled


def test_branch_delays_reuse_until_last_capture():
    graph = schedule([node("a", "x"), node("b", "a"), node("c", "b"),
                      node("out", None, op="add", inputs=["a", "c"])],
                     [unit(0, ["a"], ["x"]), unit(1, ["b"], ["a"]),
                      unit(2, ["c"], ["b"]), unit(3, ["out"], ["a", "c"])], ["out"])
    plan = plan_memory(graph, reuse_buffers=True)
    assert by_id(plan)["a"]["last_use_unit"] == 3
    assert plan["planned_allocation_count"] == 4
    assert plan["value_to_slot"]["a"] != plan["value_to_slot"]["c"]


def test_same_unit_outputs_are_distinct_and_dead_outputs_can_be_reused():
    graph = schedule([node("a", "x"), node("dead", "x"), node("b", "a"), node("c", "b"), node("out", "c")],
                     [unit(0, ["a", "dead"], ["x"]), unit(1, ["b"], ["a"]),
                      unit(2, ["c"], ["b"]), unit(3, ["out"], ["c"])], ["out"])
    plan = plan_memory(graph, reuse_buffers=True)
    assert plan["value_to_slot"] == {"a": "s0", "dead": "s1", "b": "s1", "c": "s0", "out": "s2"}
    assert by_id(plan)["dead"]["producer_unit"] == by_id(plan)["dead"]["last_use_unit"] == 0
    assert plan["planned_allocation_count"] == 3
    assert plan["reused_tensor_count"] == 2


def test_lowest_numbered_eligible_slot_is_selected():
    graph = schedule([node("a", "x"), node("dead", "x"), node("b", "x"), node("out", "b")],
                     [unit(0, ["a", "dead"], ["x"]), unit(1, ["b"], ["x"]),
                      unit(2, ["out"], ["b"])], ["out"])
    plan = plan_memory(graph, reuse_buffers=True)
    assert plan["value_to_slot"]["b"] == plan["value_to_slot"]["a"] == "s0"
    assert plan["value_to_slot"]["dead"] == "s1"
    assert plan["value_to_slot"]["out"] == "s2"  # Never borrow the free dead-output slot.


def test_free_slot_cannot_be_reused_twice_by_one_unit():
    graph = schedule([node("dead", "x"), node("a", "x"), node("b", "x"),
                      node("out", None, op="add", inputs=["a", "b"])],
                     [unit(0, ["dead"], ["x"]), unit(1, ["a", "b"], ["x"]),
                      unit(2, ["out"], ["a", "b"])], ["out"])
    plan = plan_memory(graph, reuse_buffers=True)
    assert plan["value_to_slot"] == {"dead": "s0", "a": "s0", "b": "s1", "out": "s2"}


def test_returning_only_input_leaves_all_unit_outputs_reusable():
    graph = chain()
    graph["outputs"] = ["x"]
    validate_schedule(graph)
    plan = plan_memory(graph, reuse_buffers=True)
    assert plan["value_to_slot"] == {"a": "s0", "b": "s1", "c": "s0", "out": "s1"}
    assert plan["planned_allocation_count"] == 2
    assert not any(value["is_output"] for value in plan["values"])
    assert not any(slot["pinned_output"] for slot in plan["slots"])


def test_early_final_output_stays_pinned_after_its_last_real_consumer():
    graph = chain()
    graph["outputs"], graph["output_kind"] = ["a", "out"], "tuple"
    validate_schedule(graph)
    plan = plan_memory(graph, reuse_buffers=True)
    assert by_id(plan)["a"]["last_use_unit"] == 1
    assert by_id(plan)["a"]["is_output"] is True
    assert plan["planned_allocation_count"] == 4
    assert plan["slots"][0]["values"] == ["a"]
    assert plan["slots"][0]["pinned_output"] is True


def test_final_outputs_in_same_unit_get_independent_pinned_slots():
    graph = schedule([node("a", "x"), node("b", "x")], [unit(0, ["a", "b"], ["x"])], ["a", "b"])
    plan = plan_memory(graph, reuse_buffers=True)
    assert plan["planned_allocation_count"] == 2
    assert all(slot["pinned_output"] for slot in plan["slots"])
    assert all(value["last_use_unit"] == 0 for value in plan["values"])


def test_fused_internal_nodes_never_materialize():
    graph = chain()
    graph["units"] = [unit(0, ["a", "b", "c", "out"], ["x"], ["out"])]
    validate_schedule(graph)
    for reuse in (False, True):
        plan = plan_memory(graph, reuse_buffers=reuse)
        assert plan["value_to_slot"] == {"out": "s0"}
        assert plan["logical_materialized_tensor_count"] == plan["planned_allocation_count"] == 1
        assert plan["logical_materialized_bytes"] == plan["planned_allocation_bytes"] == 32
        assert plan["reused_tensor_count"] == 0


def test_capture_indices_not_original_node_indices_define_lifetimes():
    graph = chain()
    graph["units"] = [unit(0, ["a", "b"], ["x"], ["b"]),
                      unit(1, ["c"], ["b"]), unit(2, ["out"], ["c"])]
    validate_schedule(graph)
    plan = plan_memory(graph, reuse_buffers=True)
    assert "a" not in plan["value_to_slot"]
    assert by_id(plan)["b"]["producer_unit"] == 0
    assert by_id(plan)["b"]["last_use_unit"] == 1
    assert by_id(plan)["out"]["producer_unit"] == by_id(plan)["out"]["last_use_unit"] == 2


@pytest.mark.parametrize("outputs", [["x"], ["x", "x"]])
@pytest.mark.parametrize("reuse", [False, True])
def test_zero_unit_identity_allocates_nothing(outputs, reuse):
    graph = schedule([], [], outputs)
    plan = plan_memory(graph, reuse_buffers=reuse)
    assert plan["slots"] == plan["values"] == []
    assert plan["value_to_slot"] == {}
    for key in ("logical_materialized_tensor_count", "logical_materialized_bytes", "planned_allocation_count",
                "planned_allocation_bytes", "reused_tensor_count"):
        assert plan[key] == 0


def test_input_direct_return_and_repeated_final_do_not_allocate_extra_slots():
    graph = chain()
    graph["outputs"], graph["output_kind"] = ["x", "out", "out", "x"], "tuple"
    validate_schedule(graph)
    plan = plan_memory(graph, reuse_buffers=True)
    assert "x" not in plan["value_to_slot"]
    assert plan["planned_allocation_count"] == 3
    assert [value["id"] for value in plan["values"]].count("out") == 1
    assert sum(slot["pinned_output"] for slot in plan["slots"]) == 1


@pytest.mark.parametrize("scalar_kind,value,dtype", [("float", 2.5, "float64"), ("int", 2, "int64")])
def test_scalar_constants_do_not_get_slots(scalar_kind, value, dtype):
    constant = {"id": "constant", "op": "constant", "inputs": [], "shape": [], "scalar": True,
                "dtype": dtype, "attrs": {"scalar_kind": scalar_kind, "value": value}}
    graph = schedule([constant, node("out", None, op="add", inputs=["x", "constant"])],
                     [unit(0, ["out"], ["x", "constant"])], ["out"])
    plan = plan_memory(graph, reuse_buffers=True)
    assert plan["value_to_slot"] == {"out": "s0"}
    assert plan["logical_materialized_tensor_count"] == 1
    assert plan["planned_allocation_bytes"] == 32


def test_unused_constant_and_identity_still_allocate_nothing():
    constant = {"id": "constant", "op": "constant", "inputs": [], "shape": [], "scalar": True,
                "dtype": "int64", "attrs": {"scalar_kind": "int", "value": 3}}
    graph = schedule([constant], [], ["x"])
    assert plan_memory(graph, reuse_buffers=True)["planned_allocation_count"] == 0


def test_same_numel_but_different_shapes_cannot_share():
    graph = schedule([node("a", "x"), node("b", "a"), node("c", "y", shape=(4, 2)),
                      node("out", "c", shape=(4, 2))],
                     [unit(0, ["a"], ["x"]), unit(1, ["b"], ["a"]),
                      unit(2, ["c"], ["y"], shape=(4, 2)), unit(3, ["out"], ["c"], shape=(4, 2))],
                     ["out"], inputs=[tensor(), tensor("y", (4, 2))])
    plan = plan_memory(graph, reuse_buffers=True)
    assert plan["slots"][0]["bytes"] == plan["slots"][2]["bytes"] == 32
    assert plan["value_to_slot"]["a"] != plan["value_to_slot"]["c"]
    assert plan["planned_allocation_count"] == 4


@pytest.mark.parametrize("dtype,itemsize", [("float16", 2), ("bfloat16", 2), ("float32", 4)])
def test_supported_dtype_byte_accounting(dtype, itemsize):
    plan = plan_memory(chain(dtype=dtype), reuse_buffers=True)
    assert all(slot["dtype"] == dtype for slot in plan["slots"])
    assert plan["logical_materialized_bytes"] == 4 * 8 * itemsize
    assert plan["planned_allocation_bytes"] == 3 * 8 * itemsize


def test_noncontiguous_graph_input_does_not_enter_pool():
    graph = chain()
    graph["inputs"][0]["strides"] = [1, 2]
    plan = plan_memory(graph, reuse_buffers=True)
    assert "x" not in plan["value_to_slot"]
    assert all(slot["layout"] == "contiguous" for slot in plan["slots"])
    assert plan["planned_allocation_count"] == 3


@pytest.mark.parametrize("device", ["cuda:0", "cuda:3"])
def test_device_propagates_to_all_slots(device):
    graph = chain()
    graph["inputs"][0]["device"] = device
    assert all(slot["device"] == device for slot in plan_memory(graph)["slots"])


def test_missing_device_uses_runtime_default():
    graph = chain()
    del graph["inputs"][0]["device"]
    assert all(slot["device"] == "cuda:0" for slot in plan_memory(graph)["slots"])


@pytest.mark.parametrize("bad", [None, 0, 1, "true", "false", [], {}, 1.0])
def test_reuse_flag_must_be_exact_bool(bad):
    with pytest.raises(CompileError, match="reuse_buffers"):
        plan_memory(chain(), reuse_buffers=bad)


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:-1", "cuda:00", "cuda:0\n", "", None, 0, [], {}])
def test_invalid_device_is_compile_error(device):
    graph = chain()
    graph["inputs"][0]["device"] = device
    with pytest.raises(CompileError, match="device"):
        plan_memory(graph, reuse_buffers=True)


@pytest.mark.parametrize("location", ["input", "node", "missing_input_device"])
def test_mixed_devices_are_rejected(location):
    graph = chain()
    if location == "input":
        graph["inputs"].append(tensor("y", device="cuda:1"))
    elif location == "node":
        graph["nodes"][1]["device"] = "cuda:1"
    else:
        graph["inputs"][0]["device"] = "cuda:1"
        extra = tensor("y")
        del extra["device"]
        graph["inputs"].append(extra)
    with pytest.raises(CompileError, match="mixed tensor devices"):
        plan_memory(graph, reuse_buffers=True)


@pytest.mark.parametrize("path,bad", [
    (("name",), []), (("schema_version",), True), (("output_kind",), {}),
    (("inputs",), {}), (("inputs", 0), []), (("inputs", 0, "id"), []),
    (("inputs", 0, "dtype"), []), (("inputs", 0, "dtype"), "int32"),
    (("inputs", 0, "shape"), [2, 0]), (("inputs", 0, "strides"), None),
    (("inputs", 0, "scalar"), True),
    (("nodes",), {}), (("nodes", 0), []), (("nodes", 0, "id"), {}),
    (("nodes", 0, "op"), []), (("nodes", 0, "dtype"), {}),
    (("nodes", 0, "dtype"), "float16"), (("nodes", 0, "inputs"), "x"),
    (("nodes", 0, "inputs"), [[]]), (("nodes", 0, "attrs"), []),
    (("nodes", 0, "shape"), [True, 4]), (("nodes", 0, "scalar"), True),
    (("outputs",), "out"), (("outputs",), [[]]), (("outputs",), ["missing"]),
    (("units",), {}), (("units", 0), []), (("units", 0, "id"), []),
    (("units", 0, "kind"), {}), (("units", 0, "nodes"), "a"),
    (("units", 0, "nodes"), [[]]), (("units", 0, "inputs"), "x"),
    (("units", 0, "inputs"), [{}]), (("units", 0, "inputs"), ["x", "x"]),
    (("units", 0, "outputs"), "a"), (("units", 0, "outputs"), [[]]),
    (("units", 0, "outputs"), ["a", "a"]), (("units", 0, "domain_shape"), []),
    (("nodes", 0, "layout"), "strided"), (("nodes", 0, "strides"), [1, 2]),
])
def test_malformed_fields_fail_as_compile_error_without_mutation(path, bad):
    graph = chain()
    target = graph
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    original = copy.deepcopy(graph)
    with pytest.raises(CompileError):
        plan_memory(graph, reuse_buffers=True)
    assert graph == original


@pytest.mark.parametrize("bad", [None, [], "schedule", 42])
def test_schedule_must_be_object(bad):
    with pytest.raises(CompileError, match="object"):
        plan_memory(bad)


@pytest.mark.parametrize("field", ["inputs", "outputs", "nodes"])
def test_missing_unit_boundary_list_is_rejected(field):
    graph = chain()
    del graph["units"][0][field]
    with pytest.raises(CompileError, match=field):
        plan_memory(graph)


@pytest.mark.parametrize("attrs", [{}, {"scalar_kind": "float"}, {"scalar_kind": "float", "value": []},
                                  {"scalar_kind": "int", "value": "invalid"}])
def test_malformed_constants_are_compile_errors(attrs):
    graph = chain()
    graph["nodes"].insert(0, {"id": "constant", "op": "constant", "inputs": [], "shape": [],
                              "scalar": True, "dtype": "float64", "attrs": attrs})
    with pytest.raises(CompileError):
        plan_memory(graph)


@pytest.mark.parametrize("reuse", [False, True])
def test_plan_is_deterministic_json_roundtrippable_and_does_not_mutate_schedule(reuse):
    graph = chain()
    original = copy.deepcopy(graph)
    first = plan_memory(graph, reuse_buffers=reuse)
    second = plan_memory(graph, reuse_buffers=reuse)
    assert first == second
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    assert graph == original
    first["slots"][0]["shape"][0] = 99
    first["slots"][0]["values"].append("corrupt")
    first["values"][0]["last_use_unit"] = 99
    first["value_to_slot"]["a"] = "corrupt"
    assert graph == original
    assert plan_memory(graph, reuse_buffers=reuse) == second
