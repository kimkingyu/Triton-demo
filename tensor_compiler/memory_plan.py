"""Deterministic, per-call slot planning for materialized schedule outputs.

This module only examines metadata. It neither imports a GPU framework nor
allocates storage; graph inputs and final outputs never enter the reusable pool.
"""

import math
import re

from .contract import CompileError, contiguous_strides, require, validate_schedule

MEMORY_PLAN_VERSION = "static-buffer-v1"
_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
_DEVICE = re.compile(r"cuda:(?:0|[1-9][0-9]*)\Z")


def _string(record, key, location, *, default=None):
    value = record.get(key, default)
    require(isinstance(value, str), f"{location}.{key} must be a string")
    return value


def _list(record, key, location, *, strings=False):
    value = record.get(key)
    require(isinstance(value, list), f"{location}.{key} must be a list")
    if strings:
        require(all(isinstance(item, str) for item in value),
                f"{location}.{key} must contain only strings")
    return value


def _preflight(schedule):
    """Check containers before contract's identifier/set/dict operations.

    Traverse only the schema fields used by validation and planning, rather than
    recursively inspecting arbitrary metadata. Invalid JSON-like input must fail
    with CompileError, including unhashable IDs and malformed scalar literals.
    """
    require(isinstance(schedule, dict), "schedule must be an object")
    _string(schedule, "name", "schedule")
    _string(schedule, "output_kind", "schedule")
    inputs = _list(schedule, "inputs", "schedule")
    nodes = _list(schedule, "nodes", "schedule")
    units = _list(schedule, "units", "schedule")
    _list(schedule, "outputs", "schedule", strings=True)
    for index, value in enumerate(inputs):
        location = f"schedule.inputs[{index}]"
        require(isinstance(value, dict), f"{location} must be an object")
        _string(value, "id", location)
        _string(value, "dtype", location)
        _string(value, "device", location, default="cuda:0")
        _list(value, "shape", location)
        _list(value, "strides", location)
        require(value.get("scalar", False) is False, "graph inputs must be tensors")
    for index, node in enumerate(nodes):
        location = f"schedule.nodes[{index}]"
        require(isinstance(node, dict), f"{location} must be an object")
        _string(node, "id", location)
        op = _string(node, "op", location)
        _string(node, "dtype", location)
        _list(node, "shape", location)
        _list(node, "inputs", location, strings=True)
        require(isinstance(node.get("attrs", {}), dict), f"{location}.attrs must be an object")
        if "device" in node:
            _string(node, "device", location)
        if op != "constant":
            require(node.get("scalar", False) is False, "tensor operation cannot be scalar")
    for index, unit in enumerate(units):
        location = f"schedule.units[{index}]"
        require(isinstance(unit, dict), f"{location} must be an object")
        _string(unit, "id", location)
        _string(unit, "kind", location)
        _list(unit, "domain_shape", location)
        for key in ("nodes", "inputs", "outputs"):
            _list(unit, key, location, strings=True)
    try:
        validate_schedule(schedule)
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        raise CompileError(f"invalid memory-plan schedule: {error}") from error

    # Existing graph validation constrains dtype but does not check devices.
    device = inputs[0].get("device", "cuda:0")
    require(bool(_DEVICE.fullmatch(device)), "memory planning requires an explicit cuda device index")
    for value in inputs + nodes:
        if value.get("op") == "constant":
            continue
        require(value.get("device", device) == device, "mixed tensor devices are unsupported")
    for value in inputs:
        require(value.get("device", "cuda:0") == device, "mixed tensor devices are unsupported")
    node_map = {node["id"]: node for node in nodes}
    for unit in units:
        for name in unit["outputs"]:
            node = node_map[name]
            require(node.get("layout", "contiguous") == "contiguous",
                    "materialized outputs require contiguous layout")
            require(node.get("strides", contiguous_strides(node["shape"])) == contiguous_strides(node["shape"]),
                    "materialized outputs require contiguous strides")
    return node_map, device


def plan_memory(schedule, *, reuse_buffers=False):
    """Return a JSON-compatible static plan without modifying ``schedule``.

    Lifetimes use actual unit captures and actual unit indices. ``is_output``
    pins a value through return without inventing a synthetic consumer unit.
    Reuse is strictly last_use < producer, so no launch aliases an input/output
    and outputs produced by one launch always occupy distinct slots.
    """
    require(type(reuse_buffers) is bool, "reuse_buffers must be a bool")
    node_map, device = _preflight(schedule)
    units = schedule["units"]
    final_outputs = set(schedule["outputs"])
    lifetimes = {}
    for unit_index, unit in enumerate(units):
        for name in unit["outputs"]:
            lifetimes[name] = {"producer_unit": unit_index, "last_use_unit": unit_index}
    for unit_index, unit in enumerate(units):
        for name in unit["inputs"]:
            if name in lifetimes:
                lifetimes[name]["last_use_unit"] = max(lifetimes[name]["last_use_unit"], unit_index)

    slots, values, value_to_slot = [], [], {}
    last_uses = []
    logical_bytes = 0
    for unit in units:
        for name in unit["outputs"]:
            node, lifetime = node_map[name], lifetimes[name]
            shape, dtype = node["shape"], node["dtype"]
            is_output = name in final_outputs
            size = math.prod(shape) * _DTYPE_BYTES[dtype]
            logical_bytes += size
            chosen = None
            if reuse_buffers and not is_output:
                for index, slot in enumerate(slots):
                    if (not slot["pinned_output"]
                            and last_uses[index] < lifetime["producer_unit"]
                            and slot["shape"] == shape and slot["dtype"] == dtype
                            and slot["device"] == device and slot["layout"] == "contiguous"):
                        chosen = index
                        break
            if chosen is None:
                chosen = len(slots)
                slots.append({"id": f"s{chosen}", "shape": list(shape), "dtype": dtype,
                              "device": device, "layout": "contiguous", "values": [],
                              "pinned_output": is_output, "bytes": size})
                last_uses.append(lifetime["last_use_unit"])
            slot = slots[chosen]
            slot["values"].append(name)
            last_uses[chosen] = lifetime["last_use_unit"]
            value_to_slot[name] = slot["id"]
            values.append({"id": name, "slot": slot["id"], **lifetime, "is_output": is_output})
    return {
        "policy_version": MEMORY_PLAN_VERSION,
        "reuse_buffers": reuse_buffers,
        "scope": "single_call_materialized_unit_outputs",
        "slots": slots,
        "values": values,
        "value_to_slot": value_to_slot,
        "logical_materialized_tensor_count": len(values),
        "logical_materialized_bytes": logical_bytes,
        "planned_allocation_count": len(slots),
        "planned_allocation_bytes": sum(slot["bytes"] for slot in slots),
        "reused_tensor_count": len(values) - len(slots),
    }
