"""FX / MLIR20 / GPU 之间的 schema v2；兼容不含新增运算的 v1。"""

import hashlib
import json
import math
import re

SCHEMA_VERSION = 2
TENSOR_DTYPES = {"float16", "bfloat16", "float32"}
BINARY_OPS = {"add", "sub", "mul", "div"}
UNARY_OPS = {"neg", "relu", "exp", "silu"}
REDUCE_OPS = {"sum", "amax"}
TENSOR_OPS = BINARY_OPS | UNARY_OPS | REDUCE_OPS | {"matmul", "rms_norm"}
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class CompileError(RuntimeError):
    """编译器有意拒绝的程序或无效编译产物。"""


class UnsupportedGraphError(CompileError):
    pass


class GuardError(CompileError):
    pass


class ToolchainError(CompileError):
    pass


def require(condition, message):
    if not condition:
        raise CompileError(message)


def broadcast_shape(*shapes):
    result = ()
    for shape in shapes:
        rank = max(len(result), len(shape))
        left, right = (1,) * (rank - len(result)) + result, (1,) * (rank - len(shape)) + tuple(shape)
        require(all(a == b or a == 1 or b == 1 for a, b in zip(left, right, strict=True)), f"incompatible broadcast: {result}, {shape}")
        result = tuple(max(a, b) for a, b in zip(left, right, strict=True))
    return result


def contiguous_strides(shape):
    strides, value = [], 1
    for dimension in reversed(shape):
        strides.append(value)
        value *= dimension
    return list(reversed(strides))


def stable_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def scalar_value(node):
    attrs = node["attrs"]
    require(attrs.get("scalar_kind") in ("float", "int"), "constant scalar_kind must be float or int")
    value = float(attrs["value"]) if attrs["scalar_kind"] == "float" else int(attrs["value"])
    require(math.isfinite(value), "non-finite scalar constants are unsupported")
    return value


def _shape(shape):
    return isinstance(shape, list) and 1 <= len(shape) <= 4 and all(type(d) is int and d > 0 for d in shape)


def validate_graph(graph):
    require(type(graph.get("schema_version")) is int and graph["schema_version"] in (1, SCHEMA_VERSION), "unexpected graph schema version")
    require(bool(_IDENTIFIER.fullmatch(graph.get("name", ""))), "invalid graph name")
    require(graph.get("output_kind") in ("tensor", "tuple"), "output_kind must be tensor or tuple")
    require(isinstance(graph.get("inputs"), list) and bool(graph["inputs"]), "at least one tensor input is required")
    known, common_dtype = {}, None
    for value in graph["inputs"]:
        name = value.get("id", "")
        require(bool(_IDENTIFIER.fullmatch(name)) and name not in known, "duplicate/invalid input ID")
        require(_shape(value.get("shape")), "inputs require static positive rank-1..4 shapes")
        require(value.get("dtype") in TENSOR_DTYPES, "unsupported input dtype")
        require(len(value.get("strides", [])) == len(value["shape"]) and all(type(s) is int and s >= 0 for s in value["strides"]), "invalid input strides")
        require(not value.get("requires_grad", False), "training/gradient inputs are unsupported")
        require(common_dtype is None or common_dtype == value["dtype"], "mixed tensor dtypes are unsupported")
        common_dtype = value["dtype"]
        known[name] = value
    require(isinstance(graph.get("nodes"), list), "nodes must be a list")
    for node in graph["nodes"]:
        name, op = node.get("id", ""), node.get("op")
        require(bool(_IDENTIFIER.fullmatch(name)) and name not in known, "duplicate/invalid SSA node ID")
        require(op in TENSOR_OPS | {"constant"}, f"unsupported IR operation: {op}")
        require(graph["schema_version"] >= 2 or op not in {"silu", "rms_norm"}, "schema 1 forbids silu/rms_norm")
        require(isinstance(node.get("inputs"), list) and all(arg in known for arg in node["inputs"]), "SSA use before definition")
        require(isinstance(node.get("attrs", {}), dict), "node attrs must be an object")
        if op == "constant":
            require(node.get("scalar") is True and node.get("shape") == [] and not node["inputs"], "constant must be scalar with no operands")
            require(node.get("dtype") in ("float64", "int64"), "invalid scalar dtype")
            scalar_value(node)
        else:
            require(_shape(node.get("shape")) and node.get("dtype") == common_dtype, "invalid result shape or dtype")
            require(len(node["inputs"]) == (2 if op in BINARY_OPS | {"matmul", "rms_norm"} else 1), "operation arity mismatch")
            if op == "silu":
                value = known[node["inputs"][0]]
                require(not value.get("scalar", False) and node["shape"] == value["shape"], "silu result must match tensor operand")
                require(node.get("attrs", {}) == {}, "silu does not accept attributes/inplace")
            if op == "rms_norm":
                x, weight = (known[arg] for arg in node["inputs"])
                require(not x.get("scalar", False) and not weight.get("scalar", False), "rms_norm requires tensor input and weight")
                require(weight["shape"] == [x["shape"][-1]], "rms_norm weight must be one-dimensional and match the final input dimension")
                require(node["shape"] == x["shape"], "rms_norm result must match input shape")
                attrs = node.get("attrs", {})
                eps = attrs.get("eps")
                require(set(attrs) == {"eps"} and type(eps) in (int, float) and math.isfinite(eps) and eps > 0, "rms_norm eps must be explicit, finite and positive")
        known[name] = node
    outputs = graph.get("outputs")
    require(isinstance(outputs, list) and bool(outputs) and all(value in known for value in outputs), "invalid output IDs")
    require(all(not known[value].get("scalar", False) for value in outputs), "scalar-only outputs are unsupported")
    require(graph["output_kind"] == "tuple" or len(outputs) == 1, "single tensor output needs one ID")
    return graph


def validate_schedule(schedule):
    validate_graph(schedule)
    require(isinstance(schedule.get("units"), list), "optimized MLIR exporter must provide units")
    nodes = {node["id"]: node for node in schedule["nodes"]}
    constants = {name for name, node in nodes.items() if node["op"] == "constant"}
    available = {value["id"] for value in schedule["inputs"]} | constants
    covered, unit_ids = set(), set()
    for unit in schedule["units"]:
        require(unit.get("kind") in ("pointwise", "row", "matmul", "rms_norm"), "unknown lowering domain")
        norm_nodes = [name for name in unit.get("nodes", []) if name in nodes and nodes[name]["op"] == "rms_norm"]
        if unit.get("kind") == "rms_norm" or norm_nodes:
            require(schedule["schema_version"] >= 2 and unit.get("kind") == "rms_norm" and len(norm_nodes) == 1 and unit.get("nodes") == norm_nodes, "rms_norm requires a standalone schema 2 unit")
            norm = nodes[norm_nodes[0]]
            require(unit.get("domain_shape") == norm["shape"] and unit.get("outputs") == norm_nodes and unit.get("inputs") == list(dict.fromkeys(norm["inputs"])), "invalid rms_norm unit domain/inputs/outputs")
        require(bool(_IDENTIFIER.fullmatch(unit.get("id", ""))) and unit["id"] not in unit_ids, "invalid/duplicate unit ID")
        unit_ids.add(unit["id"])
        require(_shape(unit.get("domain_shape")), "invalid lowering domain shape")
        require(isinstance(unit.get("nodes"), list) and bool(unit["nodes"]), "unit has no operations")
        require(len(unit.get("inputs", [])) == len(set(unit.get("inputs", []))), "duplicate captured unit inputs")
        require(len(unit.get("outputs", [])) == len(set(unit.get("outputs", []))), "duplicate materialized unit outputs")
        require(set(unit.get("inputs", [])).issubset(available), "unit input is not materialized")
        local = set(unit.get("inputs", [])) | constants
        for name in unit["nodes"]:
            require(name in nodes and name not in constants and name not in covered, "node missing or scheduled twice")
            require(set(nodes[name]["inputs"]).issubset(local), "unit has unresolved internal operand")
            local.add(name)
            covered.add(name)
        require(bool(unit.get("outputs")) and set(unit["outputs"]).issubset(set(unit["nodes"])), "unit output is not an internal tensor value")
        available.update(unit["outputs"])
    require(covered == set(nodes) - constants, "not all tensor operations are scheduled")
    require(set(schedule["outputs"]).issubset(available), "graph result was not materialized")
    return schedule
