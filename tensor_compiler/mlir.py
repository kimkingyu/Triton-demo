"""Textual MLIR 20 boundary for the independently built TensorGraph tool."""

import json

from .contract import scalar_value, validate_graph

_TYPES = {
    "float16": "f16", "bfloat16": "bf16", "float32": "f32",
    "float64": "f64", "int64": "i64",
}


def _type(value):
    element = _TYPES[value["dtype"]]
    if value.get("scalar", False):
        return element
    return "tensor<" + "x".join(str(d) for d in value["shape"]) + "x" + element + ">"


def _string(value):
    return json.dumps(value, ensure_ascii=True)


def emit_mlir(graph):
    """Emit one typed func.func, preserving every original SSA/output identity."""
    validate_graph(graph)
    known = {value["id"]: value for value in graph["inputs"]}
    arguments = []
    for value in graph["inputs"]:
        strides = ", ".join(str(stride) for stride in value["strides"])
        attrs = (
            f"tcg.id = {_string(value['id'])}, "
            f"tcg.strides = array<i64: {strides}>, "
            f"tcg.device = {_string(value['device'])}"
        )
        arguments.append(f"%{value['id']}: {_type(value)} {{{attrs}}}")
    for node in graph["nodes"]:
        known[node["id"]] = node
    output_types = [_type(known[name]) for name in graph["outputs"]]
    results = output_types[0] if len(output_types) == 1 else "(" + ", ".join(output_types) + ")"
    lines = [
        "module {",
        f"  func.func @main({', '.join(arguments)}) -> {results} "
        f"attributes {{tcg.output_kind = {_string(graph['output_kind'])}, tcg.schema_version = {graph['schema_version']} : i64}} {{",
    ]
    for node in graph["nodes"]:
        operands = ", ".join("%" + name for name in node["inputs"])
        operand_types = ", ".join(_type(known[name]) for name in node["inputs"])
        attrs = [f"id = {_string(node['id'])}"]
        if node["op"] == "constant":
            value = scalar_value(node)
            literal = format(value, ".17e") if node["dtype"] == "float64" else str(value)
            attrs.append(f"value = {literal} : {_type(node)}")
        elif node["op"] == "rms_norm":
            attrs.append(f"eps = {format(float(node['attrs']['eps']), '.17e')} : f64")
        elif node["op"] in {"sum", "amax"}:
            attrs.extend([f"axis = {node['attrs']['axis']} : i64", "keepdim = true"])
        lines.append(
            f"    %{node['id']} = \"tcg.{node['op']}\"({operands}) "
            f"{{{', '.join(attrs)}}} : ({operand_types}) -> {_type(node)}"
        )
    returned = ", ".join("%" + name for name in graph["outputs"])
    lines.append(f"    func.return {returned} : {', '.join(output_types)}")
    lines.extend(["  }", "}"])
    return "\n".join(lines) + "\n"
