"""从已验证的优化后编译单元生成 Triton 源码；不调用 PyTorch 计算算子。"""

from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import sys
import threading

import triton

from .contract import CompileError, contiguous_strides, require, scalar_value, validate_schedule
from .gemm_schedule import gemm_unit_decision, normalize_gemm_options

TL_DTYPES = {"float16": "tl.float16", "bfloat16": "tl.bfloat16", "float32": "tl.float32"}
_MODULES = {}
_MODULE_LOCK = threading.Lock()


@dataclass
class GeneratedUnit:
    unit: dict
    tensor_inputs: list
    output_ids: list
    source: str
    source_path: Path
    kernel: object
    grid: tuple
    launch_options: dict
    last_compiled: object = None
    gemm_decision: dict | None = None


def _values(schedule):
    return {value["id"]: value for value in schedule["inputs"] + schedule["nodes"]}


def _aligned(shape, rank):
    require(len(shape) <= rank, "tensor rank exceeds lowering domain")
    return [1] * (rank - len(shape)) + list(shape)


def _index(shape, strides, coordinates, domain):
    shape = _aligned(shape, len(domain))
    strides = [0] * (len(domain) - len(strides)) + list(strides)
    terms = []
    for size, stride, coordinate, extent in zip(shape, strides, coordinates, domain, strict=True):
        require(size == 1 or size == extent, "tensor does not broadcast to lowering domain")
        if size != 1 and stride != 0:
            terms.append(f"({coordinate}) * {stride}")
    return " + ".join(terms) or "0"


def _coords(flat, shape):
    return [f"(({flat} // {math.prod(shape[index + 1:])}) % {size})" if size > 1 else "0" for index, size in enumerate(shape)]


def _round(expression, dtype):
    return f"({expression}).to({TL_DTYPES[dtype]}).to(tl.float32)"


def _expression(node):
    operands = ["v_" + name for name in node["inputs"]]
    op = node["op"]
    if op in {"add", "sub", "mul"}:
        symbol = {"add": "+", "sub": "-", "mul": "*"}[op]
        return f"{operands[0]} {symbol} {operands[1]}"
    if op == "div":
        return f"tl.div_rn({operands[0]}, {operands[1]})"
    if op == "neg":
        return f"-{operands[0]}"
    if op == "relu":
        # 与实际 PyTorch CUDA clamp_min 一致：保留 NaN 与负零。
        return f"tl.where({operands[0]} < 0.0, 0.0, {operands[0]})"
    if op == "exp":
        return f"tl.exp({operands[0]})"
    if op == "silu":
        return f"{operands[0]} * tl.div_rn(1.0, 1.0 + tl.exp(-{operands[0]}))"
    raise CompileError(f"operation cannot be lowered as pointwise: {op}")


def _writer_mask(shape, coordinates, domain, *, skip_last=False):
    aligned = _aligned(shape, len(domain))
    return [f"({coordinate}) == 0" for index, (size, extent, coordinate) in enumerate(zip(aligned, domain, coordinates, strict=True))
            if size == 1 and extent != 1 and not (skip_last and index == len(domain) - 1)]


def unit_source(schedule, unit, *, options=None):
    validate_schedule(schedule)
    backend_options = normalize_gemm_options(options)
    decision = gemm_unit_decision(schedule, unit, backend_options)
    values = _values(schedule)
    nodes = {node["id"]: node for node in schedule["nodes"]}
    domain = unit["domain_shape"]
    kind = unit["kind"]
    tensor_inputs = [name for name in unit["inputs"] if not values[name].get("scalar", False)]
    parameters = {name: f"I{index}" for index, name in enumerate(tensor_inputs)}
    outputs = unit["outputs"]
    function = "kernel_" + unit["id"]
    args = list(parameters.values()) + [f"O{index}" for index in range(len(outputs))]
    if kind == "matmul":
        args += ["BM: tl.constexpr", "BN: tl.constexpr", "BK: tl.constexpr"]
    else:
        args += ["BLOCK: tl.constexpr"]
    lines = ["import triton", "import triton.language as tl", "", "", "@triton.jit", f"def {function}({', '.join(args)}):"]

    def emit(text):
        lines.append("    " + text)

    constants = [value for value in schedule["nodes"] if value["op"] == "constant"]
    for node in constants:
        literal = repr(scalar_value(node))
        emit(f"v_{node['id']} = tl.full((), {literal}, tl.float32)")
    if kind == "pointwise":
        emit("index = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)")
        emit(f"valid = index < {math.prod(domain)}")
        coordinates = _coords("index", domain)
        for name in tensor_inputs:
            value = values[name]
            strides = value.get("strides", contiguous_strides(value["shape"]))
            index = _index(value["shape"], strides, coordinates, domain)
            emit(f"v_{name} = tl.load({parameters[name]} + (index * 0 + {index}), mask=valid, other=0.0).to(tl.float32)")
    elif kind in {"row", "rms_norm"}:
        emit("row = tl.program_id(0).to(tl.int64)")
        emit("column = tl.arange(0, BLOCK).to(tl.int64)")
        emit(f"valid = column < {domain[-1]}")
        coordinates = _coords("row", domain[:-1]) + ["column"]
        for name in tensor_inputs:
            value = values[name]
            strides = value.get("strides", contiguous_strides(value["shape"]))
            index = _index(value["shape"], strides, coordinates, domain)
            vector = _aligned(value["shape"], len(domain))[-1] != 1
            load = f"tl.load({parameters[name]} + ({index}), mask=valid, other=0.0)" if vector else f"tl.load({parameters[name]} + ({index}))"
            emit(f"v_{name} = {load}.to(tl.float32)")
    else:
        require(len(domain) == 2, "matmul domain must be two dimensional")
        mm = [nodes[name] for name in unit["nodes"] if nodes[name]["op"] == "matmul"]
        require(len(mm) == 1 and unit["nodes"][0] == mm[0]["id"], "matmul lowering requires one leading matmul")
        mm = mm[0]
        a, b = (values[name] for name in mm["inputs"])
        require(a["dtype"] in ("float16", "bfloat16") and a["dtype"] == b["dtype"], "matmul supports FP16/BF16 only")
        m, k = a["shape"]
        kb, n = b["shape"]
        require(k == kb and domain == [m, n], "invalid matmul dimensions")
        stride_a = a.get("strides", contiguous_strides(a["shape"]))
        stride_b = b.get("strides", contiguous_strides(b["shape"]))
        emit("row = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)")
        emit("column = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)")
        emit("reduction = tl.arange(0, BK).to(tl.int64)")
        emit("acc = tl.zeros((BM, BN), tl.float32)")
        emit(f"for block in range(tl.cdiv({k}, BK)):")
        emit("    kk = block * BK + reduction")
        emit(f"    a = tl.load({parameters[mm['inputs'][0]]} + row[:, None] * {stride_a[0]} + kk[None, :] * {stride_a[1]}, mask=(row[:, None] < {m}) & (kk[None, :] < {k}), other=0.0)")
        emit(f"    b = tl.load({parameters[mm['inputs'][1]]} + kk[:, None] * {stride_b[0]} + column[None, :] * {stride_b[1]}, mask=(kk[:, None] < {k}) & (column[None, :] < {n}), other=0.0)")
        emit("    acc = tl.dot(a, b, acc)")
        emit(f"v_{mm['id']} = {_round('acc', mm['dtype'])}")
        emit(f"valid = (row[:, None] < {m}) & (column[None, :] < {n})")
        coordinates = ["row[:, None]", "column[None, :]"]
        needed = {operand for name in unit["nodes"] if nodes[name]["op"] != "matmul" for operand in nodes[name]["inputs"]}
        for name in tensor_inputs:
            if name not in needed:
                continue
            value = values[name]
            strides = value.get("strides", contiguous_strides(value["shape"]))
            index = _index(value["shape"], strides, coordinates, domain)
            emit(f"v_{name} = tl.load({parameters[name]} + (tl.zeros((BM, BN), tl.int64) + {index}), mask=valid, other=0.0).to(tl.float32)")
    for name in unit["nodes"]:
        node = nodes[name]
        if node["op"] == "matmul":
            require(kind == "matmul", "matmul cannot be emitted in another domain")
            continue
        if node["op"] == "rms_norm":
            require(kind == "rms_norm", "rms_norm requires a standalone domain")
            x, weight = node["inputs"]
            width = domain[-1]
            emit(f"mean_square = tl.sum(tl.where(valid, v_{x} * v_{x}, 0.0), axis=0) / {width}")
            emit(f"inv_rms = tl.rsqrt(mean_square + {float(node['attrs']['eps'])!r})")
            expression = f"(v_{x} * inv_rms) * v_{weight}"
        elif node["op"] in ("sum", "amax"):
            require(kind == "row", "reduction requires a row domain")
            operand = node["inputs"][0]
            input_shape = values[operand]["shape"]
            if input_shape[-1] == 1:
                expression = "v_" + operand
            else:
                neutral = "0.0" if node["op"] == "sum" else '-float("inf")'
                reduce = "sum" if node["op"] == "sum" else "max"
                expression = f"tl.{reduce}(tl.where(valid, v_{operand}, {neutral}), axis=0)"
        else:
            expression = _expression(node)
        emit(f"v_{name} = {_round(expression, node['dtype'])}")
    for index, name in enumerate(outputs):
        value = values[name]
        shape, dtype = value["shape"], value["dtype"]
        offset = _index(shape, contiguous_strides(shape), coordinates, domain)
        if kind == "pointwise":
            offset = f"index * 0 + ({offset})"
        elif kind == "matmul":
            offset = f"tl.zeros((BM, BN), tl.int64) + ({offset})"
        elif kind == "rms_norm":
            # Keep a vector pointer even for rank-1 width=1, where _index
            # otherwise folds every coordinate to a scalar constant.
            offset = f"column * 0 + ({offset})"
        if kind == "row" and _aligned(shape, len(domain))[-1] == 1:
            conditions = _writer_mask(shape, coordinates, domain, skip_last=True)
            mask = " & ".join(conditions) or "True"
        else:
            conditions = ["valid"] + _writer_mask(shape, coordinates, domain)
            mask = " & ".join(f"({condition})" for condition in conditions)
        emit(f"tl.store(O{index} + ({offset}), v_{name}.to({TL_DTYPES[dtype]}), mask={mask})")
    source = "\n".join(lines) + "\n"
    if kind == "pointwise":
        grid = (triton.cdiv(math.prod(domain), 1024),)
        options = {"BLOCK": 1024, "num_warps": 4, "num_stages": 1, "enable_fp_fusion": False}
    elif kind in {"row", "rms_norm"}:
        require(domain[-1] <= 65536, "row width exceeds declared backend scope")
        grid = (math.prod(domain[:-1]),)
        options = {"BLOCK": triton.next_power_of_2(domain[-1]), "num_warps": 4 if domain[-1] <= 2048 else 8, "num_stages": 1, "enable_fp_fusion": False}
    else:
        grid = (triton.cdiv(domain[0], decision["BM"]), triton.cdiv(domain[1], decision["BN"]))
        options = {name: decision[name] for name in ("BM", "BN", "BK", "num_warps", "num_stages")}
        options["enable_fp_fusion"] = False
    return source, function, tensor_inputs, grid, options


def load_generated_unit(schedule, unit, directory, *, options=None):
    decision = gemm_unit_decision(schedule, unit, options)
    directory.mkdir(parents=True, exist_ok=True)
    source, function, tensor_inputs, grid, options = unit_source(schedule, unit, options=options)
    path = directory / (unit["id"] + ".py")
    if path.exists():
        require(path.read_text(encoding="utf-8") == source, "generated source cache differs from expected content")
    else:
        path.write_text(source, encoding="utf-8")
    with _MODULE_LOCK:
        module = _MODULES.get(str(path))
        if module is None:
            import hashlib
            name = "tcg_generated_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:24]
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            _MODULES[str(path)] = module
    return GeneratedUnit(unit, tensor_inputs, list(unit["outputs"]), source, path,
                         getattr(module, function), grid, options, gemm_decision=decision)
