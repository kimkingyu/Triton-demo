"""TileLang 0.1.15 lowering of verified optimized schedule units (no Torch fallback)."""

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import threading

from .contract import CompileError, contiguous_strides, require, scalar_value, validate_schedule
from .gemm_schedule import gemm_unit_decision, normalize_gemm_options

_MODULES = {}
_MODULE_LOCK = threading.Lock()
_COMPILE_FLAGS = ["--fmad=false", "--prec-div=true", "--prec-sqrt=true"]
_PASS_CONFIGS = {"tl.enable_fast_math": False, "tl.disable_warp_specialized": True}
_POINTWISE = {"add", "sub", "mul", "div", "neg", "relu", "exp", "silu"}


def _options(options):
    options = normalize_gemm_options(options)
    return {"num_stages": options["num_stages"], "threads": 128, "BM": 32, "BN": 32, "BK": 32}


def _coords(flat, shape):
    return [f"(({flat} // {math.prod(shape[i + 1:])}) % {size})" if size != 1 else "0"
            for i, size in enumerate(shape)]


def _aligned(shape, domain):
    require(len(shape) <= len(domain), "tensor rank exceeds TileLang unit domain")
    result = [1] * (len(domain) - len(shape)) + list(shape)
    require(all(s == 1 or s == d for s, d in zip(result, domain, strict=True)),
            "tensor does not broadcast to TileLang unit domain")
    return result


def _access(parameter, shape, coordinates, domain):
    aligned = _aligned(shape, domain)
    indices = ["0" if size == 1 else coordinate for size, coordinate in zip(aligned, coordinates, strict=True)]
    return parameter + "[" + ", ".join(indices[-len(shape):]) + "]"


def _cast(expression, dtype):
    # Each original node rounds to its declared dtype before its consumers see FP32.
    return f'T.Cast("float32", T.Cast("{dtype}", {expression}))'


def _expression(node):
    args = ["v_" + name for name in node["inputs"]]
    op = node["op"]
    if op in {"add", "sub", "mul"}:
        return f"({args[0]} { {'add': '+', 'sub': '-', 'mul': '*'}[op]} {args[1]})"
    if op == "div":
        return f"T.ieee_fdiv({args[0]}, {args[1]})"
    if op == "neg":
        return f"(-{args[0]})"
    if op == "relu":
        # select, unlike max, preserves NaN and the sign bit of negative zero.
        return f"T.if_then_else({args[0]} < T.float32(0), T.float32(0), {args[0]})"
    if op == "exp":
        return f"T.exp({args[0]})"
    if op == "silu":
        return f"({args[0]} / (T.float32(1) + T.exp(-{args[0]})))"
    raise CompileError(f"TileLang does not support pointwise operation: {op}")


def unit_source(schedule, unit, *, options=None):
    """Return source, function name, tensor inputs, launch grid and fixed options."""
    validate_schedule(schedule)
    require(unit in schedule["units"], "TileLang unit is not part of the validated schedule")
    launch_options = _options(options)
    decision = gemm_unit_decision(schedule, unit, options)
    if decision is not None:
        launch_options.update({name: decision[name] for name in ("BM", "BN", "BK", "threads", "num_stages")})
    values = {value["id"]: value for value in schedule["inputs"] + schedule["nodes"]}
    nodes = {node["id"]: node for node in schedule["nodes"]}
    for value in schedule["inputs"]:
        require(value["strides"] == contiguous_strides(value["shape"]),
                f"TileLang requires canonical contiguous strides: {value['id']}")
    require(all(math.prod(value["shape"]) <= 2 ** 31 - 1 for value in values.values()),
            "TileLang tensor element count exceeds the declared 32-bit index scope")
    kind, domain = unit["kind"], unit["domain_shape"]
    require(kind in {"pointwise", "matmul", "rms_norm"},
            f"TileLang does not support generic row/reduction units: {kind}")
    for name in unit["nodes"]:
        require(nodes[name]["op"] in _POINTWISE | {"matmul", "rms_norm"},
                f"TileLang unsupported operation: {nodes[name]['op']}")
    tensor_inputs = [name for name in unit["inputs"] if not values[name].get("scalar", False)]
    parameters = {name: f"I{i}" for i, name in enumerate(tensor_inputs)}
    annotations = [f'{parameters[name]}: T.Tensor({tuple(values[name]["shape"])!r}, "{values[name]["dtype"]}")'
                   for name in tensor_inputs]
    annotations += [f'O{i}: T.Tensor({tuple(values[name]["shape"])!r}, "{values[name]["dtype"]}")'
                    for i, name in enumerate(unit["outputs"])]
    function = "kernel_" + unit["id"]
    lines = ["import tilelang.language as T", "", "@T.prim_func", f"def {function}({', '.join(annotations)}):"]

    def emit(text, indent=1):
        lines.append("    " * indent + text)

    if kind == "rms_norm":
        require(len(unit["nodes"]) == 1, "TileLang RMSNorm must be a standalone unit")
        node = nodes[unit["nodes"][0]]
        require(node["op"] == "rms_norm" and node["shape"] == domain, "invalid TileLang RMSNorm domain")
        x, weight = node["inputs"]
        width, rows = domain[-1], math.prod(domain[:-1])
        require(values[x]["shape"] == domain and values[weight]["shape"] == [width], "invalid TileLang RMSNorm inputs")
        require(width <= 65536, "TileLang RMSNorm width exceeds declared scope")
        eps = node["attrs"]["eps"]
        require(isinstance(eps, (int, float)) and math.isfinite(eps) and eps > 0, "RMSNorm epsilon must be positive and finite")
        block = 1 << (width - 1).bit_length()
        emit(f"with T.Kernel({rows}, threads=128) as row:")
        emit(f'power = T.alloc_fragment((1, {block}), "float32")', 2)
        emit('total = T.alloc_fragment((1,), "float32")', 2)
        emit(f"for i, j in T.Parallel(1, {block}):", 2)
        coordinates = _coords("row", domain[:-1]) + ["j"]
        load = _access(parameters[x], domain, coordinates, domain)
        emit(f"if j < {width}:", 3)
        emit(f'xv = T.Cast("float32", {load})', 4)
        emit("power[i, j] = xv * xv", 4)
        emit("else:", 3)
        emit("power[i, j] = T.float32(0)", 4)
        emit("T.reduce_sum(power, total, dim=1)", 2)
        emit(f"for j in T.Parallel({block}):", 2)
        emit(f"if j < {width}:", 3)
        emit(f'xv = T.Cast("float32", {load})', 4)
        emit(f'inverse = T.rsqrt(total[0] / T.float32({width}) + T.float32({eps!r}))', 4)
        emit(f'normalized = (xv * inverse) * T.Cast("float32", {parameters[weight]}[j])', 4)
        emit(f'{_access("O0", domain, coordinates, domain)} = T.Cast("{node["dtype"]}", normalized)', 4)
        grid = (rows,)
        return "\n".join(lines) + "\n", function, tensor_inputs, grid, launch_options

    if kind == "matmul":
        require(len(domain) == 2, "TileLang GEMM requires a 2D domain")
        mm_nodes = [nodes[name] for name in unit["nodes"] if nodes[name]["op"] == "matmul"]
        require(len(mm_nodes) == 1 and unit["nodes"][0] == mm_nodes[0]["id"], "TileLang GEMM requires one leading matmul")
        mm = mm_nodes[0]
        a, b = [values[name] for name in mm["inputs"]]
        require(a["dtype"] in {"float16", "bfloat16"} and b["dtype"] == a["dtype"], "TileLang GEMM supports FP16/BF16 only")
        require(len(a["shape"]) == len(b["shape"]) == 2, "TileLang GEMM inputs must be 2D")
        m, k = a["shape"]
        kb, n = b["shape"]
        require(k == kb and domain == [m, n], "TileLang GEMM dimensions mismatch")
        bm, bn, bk = (launch_options[name] for name in ("BM", "BN", "BK"))
        emit(f"with T.Kernel({math.ceil(m / bm)}, {math.ceil(n / bn)}, threads=128) as (bx, by):")
        emit(f'A_shared = T.alloc_shared(({bm}, {bk}), "{a["dtype"]}")', 2)
        emit(f'B_shared = T.alloc_shared(({bk}, {bn}), "{b["dtype"]}")', 2)
        emit(f'acc = T.alloc_fragment(({bm}, {bn}), "float32")', 2)
        emit("T.clear(acc)", 2)
        emit(f'for block in T.Pipelined({math.ceil(k / bk)}, num_stages={launch_options["num_stages"]}):', 2)
        emit(f'T.copy({parameters[mm["inputs"][0]]}[bx * {bm}, block * {bk}], A_shared, disable_tma=True)', 3)
        emit(f'T.copy({parameters[mm["inputs"][1]]}[block * {bk}, by * {bn}], B_shared, disable_tma=True)', 3)
        emit("T.gemm(A_shared, B_shared, acc)", 3)
        emit(f"for i, j in T.Parallel({bm}, {bn}):", 2)
        emit(f"if bx * {bm} + i < {m} and by * {bn} + j < {n}:", 3)
        coordinates, body_indent = [f"(bx * {bm} + i)", f"(by * {bn} + j)"], 4
        needed = {arg for name in unit["nodes"][1:] for arg in nodes[name]["inputs"]} | set(unit["outputs"])
        emit(f'v_{mm["id"]} = {_cast("acc[i, j]", mm["dtype"])}', body_indent)
        grid = (math.ceil(m / bm), math.ceil(n / bn))
    else:
        require(not any(nodes[name]["op"] in {"matmul", "rms_norm"} for name in unit["nodes"]), "non-pointwise node in TileLang pointwise unit")
        count = math.prod(domain)
        emit(f"with T.Kernel({math.ceil(count / 256)}, threads=128) as bx:")
        emit("for lane in T.Parallel(256):", 2)
        emit("index = bx * 256 + lane", 3)
        emit(f"if index < {count}:", 3)
        coordinates, body_indent = _coords("index", domain), 4
        needed = set(tensor_inputs)
        grid = (math.ceil(count / 256),)
    for name in tensor_inputs:
        if name in needed:
            access = _access(parameters[name], values[name]["shape"], coordinates, domain)
            emit(f'v_{name} = T.Cast("float32", {access})', body_indent)
    constants = [node for node in schedule["nodes"] if node["op"] == "constant"]
    for node in constants:
        emit(f'v_{node["id"]} = T.float32({float(scalar_value(node))!r})', body_indent)
    for name in unit["nodes"]:
        node = nodes[name]
        if node["op"] == "matmul":
            continue
        emit(f'v_{name} = {_cast(_expression(node), node["dtype"])}', body_indent)
    for i, name in enumerate(unit["outputs"]):
        value = values[name]
        aligned = _aligned(value["shape"], domain)
        mask = [f"{coord} == 0" for coord, size, extent in zip(coordinates, aligned, domain, strict=True) if size == 1 and extent != 1]
        output_indent = body_indent
        if mask:
            emit("if " + " and ".join(mask) + ":", body_indent)
            output_indent += 1
        access = _access(f"O{i}", value["shape"], coordinates, domain)
        emit(f'{access} = T.Cast("{value["dtype"]}", v_{name})', output_indent)
    return "\n".join(lines) + "\n", function, tensor_inputs, grid, launch_options


@dataclass
class GeneratedTileLangUnit:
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

    def launch(self, arguments, outputs):
        require(len(arguments) == len(self.tensor_inputs) and len(outputs) == len(self.output_ids), "TileLang launch argument count mismatch")
        # out_idx=[] treats every tensor, including outputs, as caller-owned storage.
        # TVM FFI obtains the current Torch CUDA stream via the DLPack exchange API.
        self.kernel(*arguments, *outputs)
        self.last_compiled = self.kernel
        return self.last_compiled

    def export_artifacts(self, directory):
        require(self.last_compiled is not None, "TileLang kernel must launch before artifact export")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files, unavailable = {}, {}

        def save(stage, content, suffix):
            content = content if isinstance(content, bytes) else str(content).encode("utf-8")
            path = directory / ("kernel." + suffix)
            path.write_bytes(content)
            files[stage] = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}

        compiled = self.last_compiled
        save("source", self.source, "py")
        save("tilelang_ir", compiled.prim_func.script(), "tir")
        save("cuda", compiled.get_kernel_source(), "cu")
        artifact = compiled.artifact
        module_formats = {}
        if artifact is not None:
            tvm = _tilelang().tvm
            for stage, attribute in (("host_ir", "host_mod"), ("device_ir", "device_mod")):
                module = getattr(artifact, attribute, None)
                if isinstance(module, tvm.IRModule):
                    save(stage, module.script(), stage + ".tir")
                elif module is not None:
                    # v0.1.15's host_mod can be a source/runtime module,
                    # despite its IRModule annotation in CompiledArtifact.
                    try:
                        text = module.inspect_source()
                        if text:
                            actual_stage = "host_llvm_ir" if "target triple" in text else "host_source"
                            save(actual_stage, text, "host.ll" if actual_stage == "host_llvm_ir" else "host.txt")
                    except Exception as exc:
                        unavailable[stage] = f"{type(exc).__name__}: {exc}"
            runtime = getattr(artifact, "rt_mod", None)
            if runtime is not None:
                for i, module in enumerate(getattr(runtime, "imports", [])):
                    try:
                        formats = list(module.get_write_formats())
                        module_formats[str(i)] = formats
                        for fmt in ("cubin", "ptx"):
                            if fmt not in formats:
                                continue
                            path = directory / f"kernel.{i}.{fmt}"
                            module.write_to_file(str(path), fmt)
                            if path.is_file():
                                stage = fmt if i == 0 else f"{fmt}_{i}"
                                content = path.read_bytes()
                                files[stage] = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
                        stage = "ptx" if i == 0 else f"ptx_{i}"
                        if stage not in files:
                            # Some runtime modules allow source inspection but
                            # advertise no writable file formats.
                            text = module.inspect_source("ptx")
                            if text and ".version" in text and ".target" in text:
                                save(stage, text, f"{i}.ptx")
                    except Exception as exc:
                        unavailable[f"device_module_{i}"] = f"{type(exc).__name__}: {exc}"
        if not any(stage.startswith("ptx") for stage in files):
            unavailable["ptx"] = "No readable PTX retained by the compiled runtime module; export does not recompile another binary"
        path = directory / "kernel.so"
        try:
            compiled.export_library(str(path))
            if path.is_file():
                content = path.read_bytes()
                files["library"] = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
        except Exception as exc:
            unavailable["library"] = f"{type(exc).__name__}: {exc}"
        return {"files": files, "resources": {"n_regs_driver_reported": getattr(compiled, "n_regs", None),
                "n_spills_driver_reported": getattr(compiled, "n_spills", None), "shared_memory_bytes": None,
                "n_max_threads_driver_reported": getattr(compiled, "n_max_threads", None),
                "execution_backend": compiled.execution_backend, "target": str(compiled.target),
                "compile_flags": list(compiled.compile_flags or []), "pass_configs": dict(compiled.pass_configs or {}),
                "parameter_count": len(compiled.params), "output_indices": list(compiled.out_idx),
                "device_module_write_formats": module_formats,
                "tilelang_version": _tilelang().__version__}, "unavailable": unavailable}


def _tilelang():
    try:
        import tilelang
    except ImportError as exc:
        raise CompileError("TileLang backend requires tilelang[nvcc]==0.1.15 in the selected isolated environment") from exc
    require(tilelang.__version__.split("+")[0] == "0.1.15", f"TileLang backend requires 0.1.15, got {tilelang.__version__}")
    return tilelang


def load_generated_unit(schedule, unit, directory, *, options=None):
    source, function, tensor_inputs, grid, launch_options = unit_source(schedule, unit, options=options)
    tilelang = _tilelang()
    import torch

    require(torch.cuda.is_available(), "TileLang compilation requires an available CUDA device")
    capability = torch.cuda.get_device_capability()
    key = hashlib.sha256(json.dumps({"source": source, "tilelang": tilelang.__version__,
        "capability": capability, "options": launch_options, "flags": _COMPILE_FLAGS,
        "pass_configs": _PASS_CONFIGS}, sort_keys=True).encode()).hexdigest()
    function_key = function + "_" + key[:24]
    source = source.replace("def " + function + "(", "def " + function_key + "(", 1)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (unit["id"] + "_" + key[:24] + ".py")
    if path.exists():
        require(path.read_text(encoding="utf-8") == source, "TileLang generated source cache mismatch")
    else:
        path.write_text(source, encoding="utf-8")
    with _MODULE_LOCK:
        kernel = _MODULES.get(key)
        if kernel is None:
            name = "tcg_tilelang_" + key
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
                kernel = tilelang.compile(getattr(module, function_key), out_idx=[], execution_backend="tvm_ffi",
                    target={"kind": "cuda", "arch": f"sm_{capability[0]}{capability[1]}"},
                    pass_configs=dict(_PASS_CONFIGS), compile_flags=list(_COMPILE_FLAGS))
            except Exception as exc:
                sys.modules.pop(name, None)
                raise CompileError(f"TileLang compilation failed for {unit['id']}: {type(exc).__name__}: {exc}") from exc
            _MODULES[key] = kernel
    return GeneratedTileLangUnit(unit, tensor_inputs, list(unit["outputs"]), source, path, kernel,
                                 grid, launch_options, gemm_decision=gemm_unit_decision(schedule, unit, options))
