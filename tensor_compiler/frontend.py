"""Restricted, non-executing FX capture into the frozen TensorGraph schema."""

import builtins
import math
import operator

import torch
import torch.nn.functional as functional
from torch.fx import GraphModule, Node, symbolic_trace

from .contract import (
    CompileError,
    SCHEMA_VERSION,
    UnsupportedGraphError,
    broadcast_shape,
    validate_graph,
)

_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_BINARY = {"add", "sub", "mul", "div"}
_UNARY = {"neg", "relu", "exp", "silu"}
_METHODS = {
    "add": "add", "__add__": "add",
    "sub": "sub", "subtract": "sub", "__sub__": "sub",
    "mul": "mul", "multiply": "mul", "__mul__": "mul",
    "div": "div", "divide": "div", "true_divide": "div", "__truediv__": "div",
    "neg": "neg", "negative": "neg", "__neg__": "neg",
    "relu": "relu", "exp": "exp", "sum": "sum", "amax": "amax",
    "matmul": "matmul", "__matmul__": "matmul",
}
_TARGETS = {
    operator.add: "add", operator.sub: "sub", operator.mul: "mul",
    operator.truediv: "div", operator.neg: "neg", operator.matmul: "matmul",
    torch.add: "add", torch.sub: "sub", torch.subtract: "sub",
    torch.mul: "mul", torch.multiply: "mul",
    torch.div: "div", torch.divide: "div", torch.true_divide: "div",
    torch.neg: "neg", torch.negative: "neg", torch.relu: "relu",
    torch.exp: "exp", torch.sum: "sum", torch.amax: "amax", torch.matmul: "matmul",
    functional.relu: "relu", functional.silu: "silu",
    functional.rms_norm: "rms_norm", torch.rms_norm: "rms_norm",
}
# Explicit overload allow-list; arbitrary aten/custom targets never get inferred
# from their name. This also accepts make_fx/export-style GraphModules.
for _name, _overloads, _op in (
    ("add", ("Tensor", "Scalar"), "add"),
    ("sub", ("Tensor", "Scalar"), "sub"),
    ("mul", ("Tensor", "Scalar"), "mul"),
    ("div", ("Tensor", "Scalar"), "div"),
    ("neg", ("default",), "neg"),
    ("relu", ("default",), "relu"),
    ("exp", ("default",), "exp"),
    ("silu", ("default",), "silu"),
    ("rms_norm", ("default",), "rms_norm"),
    ("_fused_rms_norm", ("default",), "rms_norm"),
    ("sum", ("dim_IntList",), "sum"),
    ("amax", ("default",), "amax"),
    ("matmul", ("default",), "matmul"),
    ("mm", ("default",), "matmul"),
):
    for _overload in _overloads:
        _TARGETS[getattr(getattr(torch.ops.aten, _name), _overload)] = _op


def _reject(message):
    raise UnsupportedGraphError(message)


def _input_specs(example_inputs, validate_cuda):
    if validate_cuda and torch.is_autocast_enabled("cuda"):
        _reject("autocast is unsupported; use explicit tensor dtypes with autocast disabled")
    if not isinstance(example_inputs, (list, tuple)) or not example_inputs:
        _reject("example_inputs must be a nonempty list/tuple of tensors")
    specs = []
    common_dtype, common_device = None, None
    for index, tensor in enumerate(example_inputs):
        if not isinstance(tensor, torch.Tensor):
            _reject("only explicit tensor inputs are supported")
        if tensor.layout != torch.strided:
            _reject("only strided tensors are supported")
        if tensor.is_neg() or tensor.is_conj():
            _reject("lazy negative/conjugate tensor views are unsupported")
        if tensor.dtype not in _DTYPE_NAMES:
            _reject(f"unsupported input dtype: {tensor.dtype}")
        if tensor.requires_grad:
            _reject("training/requires_grad inputs are unsupported")
        shape, strides = list(tensor.shape), list(tensor.stride())
        if not 1 <= len(shape) <= 4 or any(type(d) is not int or d <= 0 for d in shape):
            _reject("inputs require static positive rank-1..4 shapes")
        if any(type(s) is not int or s < 0 for s in strides):
            _reject("only static nonnegative read-only strides are supported")
        if validate_cuda and tensor.device.type != "cuda":
            _reject("CUDA tensor inputs are required (CPU is only a frontend test mode)")
        if common_dtype is not None and tensor.dtype != common_dtype:
            _reject("mixed tensor dtypes are unsupported")
        if common_device is not None and tensor.device != common_device:
            _reject("mixed tensor devices are unsupported")
        common_dtype, common_device = tensor.dtype, tensor.device
        specs.append({
            "id": f"arg{index}", "shape": shape, "dtype": _DTYPE_NAMES[tensor.dtype],
            "strides": strides, "device": str(tensor.device), "requires_grad": False,
        })
    return specs


def _arguments(node, op, static_values=None):
    """Normalize only explicitly supported positional/keyword signatures."""
    args, kwargs = list(node.args), dict(node.kwargs)
    if not args:
        for key in ("input", "self"):
            if key in kwargs:
                args.append(kwargs.pop(key))
                break
    if op in _BINARY | {"matmul"}:
        if len(args) == 1 and "other" in kwargs:
            args.append(kwargs.pop("other"))
        if len(args) != 2:
            _reject(f"{op} requires exactly two operands")
        if op in {"add", "sub"} and "alpha" in kwargs:
            alpha = kwargs.pop("alpha")
            if type(alpha) not in (int, float) or alpha != 1:
                _reject("nondefault alpha is unsupported; no implicit algebraic rewriting")
        if kwargs:
            _reject(f"unsupported {op} kwargs: {sorted(kwargs)}")
        return args, {}
    if op == "rms_norm":
        if not args or len(args) > 4:
            _reject("unsupported rms_norm signature")
        for name, positional in zip(("normalized_shape", "weight", "eps"), args[1:]):
            if name in kwargs:
                _reject(f"duplicate {name} argument")
            kwargs[name] = positional
        shape = kwargs.pop("normalized_shape", None)
        static_values = static_values or {}
        if isinstance(shape, Node):
            shape = static_values.get(shape)
        if isinstance(shape, (list, tuple)):
            shape = [static_values.get(value) if isinstance(value, Node) else value for value in shape]
        weight, eps = kwargs.pop("weight", None), kwargs.pop("eps", None)
        if kwargs or not isinstance(weight, Node):
            _reject("rms_norm requires an explicit tensor weight")
        if not isinstance(shape, (list, tuple)) or len(shape) != 1 or type(shape[0]) is not int or shape[0] <= 0:
            _reject("rms_norm requires a static one-dimensional normalized_shape")
        if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
            _reject("rms_norm eps must be explicit, finite and positive")
        return [args[0], weight], {"eps": float(eps), "normalized_shape": list(shape)}
    if op in _UNARY:
        if op in {"relu", "silu"} and node.target in (functional.relu, functional.silu):
            if len(args) == 2:
                if "inplace" in kwargs:
                    _reject("duplicate inplace argument")
                kwargs["inplace"] = args.pop()
            if "inplace" in kwargs and kwargs.pop("inplace") is not False:
                _reject(f"in-place {op} is unsupported")
        if len(args) != 1 or kwargs:
            _reject(f"unsupported {op} arguments/kwargs")
        return args, {}
    if op in {"sum", "amax"}:
        if not args or len(args) > 3:
            _reject(f"unsupported {op} signature")
        for name, positional in zip(("dim", "keepdim"), args[1:]):
            if name in kwargs:
                _reject(f"duplicate {name} argument")
            kwargs[name] = positional
        dim, keepdim = kwargs.pop("dim", None), kwargs.pop("keepdim", False)
        if "dtype" in kwargs and kwargs["dtype"] is None:
            kwargs.pop("dtype")
        if kwargs:
            _reject(f"unsupported {op} kwargs: {sorted(kwargs)}")
        if isinstance(dim, (list, tuple)) and len(dim) == 1:
            dim = dim[0]
        if type(dim) is not int or keepdim is not True:
            _reject("only a single last-axis reduction with keepdim=True is supported")
        return [args[0]], {"axis": dim, "keepdim": True}
    _reject(f"unsupported operation {op}")


def capture_graph(fn_or_GraphModule, example_inputs, *, validate_cuda=True):
    """Capture a static inference graph without running the supplied computation.

    ``validate_cuda=False`` is strictly a CPU frontend/oracle testing facility;
    it does not enable a CPU compiler backend. New tensor results are contiguous;
    direct-input and repeated output IDs retain their observable aliases.
    """
    inputs = _input_specs(example_inputs, validate_cuda)
    if isinstance(fn_or_GraphModule, GraphModule):
        gm = fn_or_GraphModule
    else:
        if isinstance(fn_or_GraphModule, torch.nn.Module) and fn_or_GraphModule.training:
            _reject("training modules are unsupported; call eval() for inference")
        trace_root = fn_or_GraphModule
        # FX needs a Python function as its root, not a builtin torch target.
        # Explicit wrappers also keep optional default arguments (e.g. inplace)
        # from accidentally becoming extra tensor placeholders.
        if any(fn_or_GraphModule is target for target in _TARGETS):
            target = fn_or_GraphModule
            if len(inputs) == 1:
                trace_root = lambda x: target(x)
            elif len(inputs) == 2:
                trace_root = lambda x, y: target(x, y)
            else:
                _reject("builtin root target expects one or two tensor inputs")
        try:
            gm = symbolic_trace(trace_root)
        except Exception as error:
            raise UnsupportedGraphError(
                f"FX capture failed (dynamic control flow/unsupported Python): {error}"
            ) from error
    nodes, values, metadata = [], {}, {value["id"]: value for value in inputs}
    placeholder_count, outputs, output_kind = 0, None, None
    static_values = {}
    fused_norm_results = set()

    def operand(value):
        if isinstance(value, Node):
            if value in fused_norm_results:
                _reject("fused rms_norm tuple requires result[0]; auxiliary statistics are unsupported")
            if value not in values:
                _reject(f"unresolved FX value: {value.name}")
            return values[value]
        if type(value) not in (int, float):
            _reject(f"unsupported operand/constant type: {type(value).__name__}")
        if type(value) is float and not math.isfinite(value):
            _reject("non-finite scalar constants are unsupported")
        if type(value) is int and not -(2**63) <= value < 2**63:
            _reject("integer scalar constants must fit signed int64")
        name = f"v{len(nodes)}"
        scalar_kind = "float" if type(value) is float else "int"
        constant = {
            "id": name, "op": "constant", "inputs": [], "shape": [],
            "dtype": "float64" if scalar_kind == "float" else "int64", "scalar": True,
            "attrs": {"scalar_kind": scalar_kind, "value": repr(value)},
        }
        nodes.append(constant)
        metadata[name] = constant
        return name

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if placeholder_count >= len(inputs):
                _reject("example input count does not match FX placeholders")
            values[node] = inputs[placeholder_count]["id"]
            placeholder_count += 1
        elif node.op == "call_function" and node.target is builtins.getattr:
            if len(node.args) != 2 or node.kwargs or node.args[1] != "shape" or node.args[0] not in values:
                _reject("only static input tensor shape queries are supported")
            static_values[node] = tuple(metadata[values[node.args[0]]]["shape"])
        elif node.op == "call_function" and node.target is operator.getitem and len(node.args) == 2 and node.args[0] in fused_norm_results:
            if node.kwargs or type(node.args[1]) is not int or node.args[1] not in (0, 1):
                _reject("invalid fused rms_norm output projection")
            if node.args[1] == 0:
                values[node] = values[node.args[0]]
            elif node.users:
                _reject("fused rms_norm auxiliary statistics are unsupported")
        elif node.op == "call_function" and node.target is operator.getitem:
            if len(node.args) != 2 or node.kwargs or node.args[0] not in static_values or type(node.args[1]) is not int:
                _reject("only static shape indexing is supported")
            try:
                static_values[node] = static_values[node.args[0]][node.args[1]]
            except (TypeError, IndexError) as error:
                raise UnsupportedGraphError("invalid static shape index") from error
        elif node.op in ("call_function", "call_method"):
            op = _TARGETS.get(node.target) if node.op == "call_function" else _METHODS.get(node.target)
            if op is None:
                _reject(f"unsupported FX {node.op} target: {node.target}")
            operands, attrs = _arguments(node, op, static_values)
            ids = [operand(value) for value in operands]
            metas = [metadata[name] for name in ids]
            tensors = [value for value in metas if not value.get("scalar", False)]
            if not tensors:
                _reject("scalar-only computations are unsupported")
            if op in _BINARY:
                try:
                    shape = list(broadcast_shape(*(value["shape"] for value in metas)))
                except CompileError as error:
                    raise UnsupportedGraphError(str(error)) from error
            elif op in _UNARY:
                if len(tensors) != 1 or metas[0].get("scalar", False):
                    _reject(f"{op} requires a tensor operand")
                shape = list(tensors[0]["shape"])
            elif op == "rms_norm":
                if len(tensors) != 2 or tensors[1]["shape"] != [tensors[0]["shape"][-1]]:
                    _reject("rms_norm weight must be one-dimensional and match the final input dimension")
                shape = list(tensors[0]["shape"])
                if attrs.pop("normalized_shape") != [shape[-1]]:
                    _reject("rms_norm normalized_shape must match the final input dimension")
            elif op in {"sum", "amax"}:
                shape = list(tensors[0]["shape"])
                if attrs["axis"] not in (-1, len(shape) - 1):
                    _reject("only the last reduction axis is supported")
                attrs["axis"] = -1
                shape[-1] = 1
            else:
                if len(tensors) != 2 or any(len(value["shape"]) != 2 for value in tensors):
                    _reject("matmul requires two rank-2 tensor operands")
                left, right = (value["shape"] for value in tensors)
                if left[1] != right[0]:
                    _reject("matmul contraction dimensions do not match")
                if inputs[0]["dtype"] == "float32":
                    _reject("float32 matmul is unsupported; TF32 is not silently enabled")
                shape = [left[0], right[1]]
            result = {
                "id": f"v{len(nodes)}", "op": op, "inputs": ids, "shape": shape,
                "dtype": inputs[0]["dtype"], "attrs": attrs,
            }
            nodes.append(result)
            metadata[result["id"]] = result
            values[node] = result["id"]
            if node.target is torch.ops.aten._fused_rms_norm.default:
                fused_norm_results.add(node)
        elif node.op == "output":
            result = node.args[0]
            output_kind = "tuple" if isinstance(result, tuple) else "tensor"
            result_values = result if isinstance(result, tuple) else (result,)
            if not result_values or not all(isinstance(value, Node) for value in result_values):
                _reject("outputs must be a tensor or nonempty flat tuple of tensors")
            outputs = [operand(value) for value in result_values]
        else:
            _reject(f"unsupported FX node kind: {node.op}; get_attr/call_module are not lowered")
    if placeholder_count != len(inputs):
        _reject("example input count does not match FX placeholders")
    graph = {
        "schema_version": SCHEMA_VERSION, "name": "main", "inputs": inputs, "nodes": nodes,
        "outputs": outputs, "output_kind": output_kind,
    }
    try:
        return validate_graph(graph)
    except CompileError as error:
        raise UnsupportedGraphError(str(error)) from error
