"""端到端入口：FX → MLIR20 C++ Pass → 共享编译单元 → 显式选择 GPU 后端。"""

import hashlib
import json
from pathlib import Path
import threading
import time

import torch
import triton

from .contract import CompileError, stable_hash, validate_schedule
from .frontend import capture_graph
from .execution import dependency_versions, validate_backend
from .runtime import CompiledProgram
from .gemm_schedule import GEMM_POLICY_VERSION
from .memory_plan import MEMORY_PLAN_VERSION
from .toolchain import ensure_tool, optimize_graph, source_digest

ROOT = Path(__file__).resolve().parents[1]
_CACHE = {}
_CACHE_LOCK = threading.Lock()
_HITS = 0
_MISSES = 0


def python_source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cache_info():
    return {"size": len(_CACHE), "hits": _HITS, "misses": _MISSES}


def clear_compilation_cache():
    """仅清理本进程编译对象，不删除已有文件或数据。"""
    global _HITS, _MISSES
    with _CACHE_LOCK:
        _CACHE.clear()
        _HITS = _MISSES = 0


def compile_program(fn_or_graph, example_inputs, *, fusion=True, cache=True,
                    artifact_root=None, backend_target="triton", backend_options=None,
                    reuse_buffers=False):
    global _HITS, _MISSES
    if type(fusion) is not bool or type(cache) is not bool:
        raise CompileError("fusion/cache switches must be bool")
    if type(reuse_buffers) is not bool:
        raise CompileError("reuse_buffers must be bool")
    backend_target, options = validate_backend(backend_target, backend_options)
    versions = dependency_versions(backend_target)
    start = time.perf_counter()
    graph = capture_graph(fn_or_graph, example_inputs, validate_cuda=True)
    binary = ensure_tool()
    identity = {
        "schema_version": graph["schema_version"], "cache_format_version": 3,
        "graph": graph, "fusion": fusion,
        "reuse_buffers": reuse_buffers, "memory_plan_version": MEMORY_PLAN_VERSION,
        "backend_target": backend_target, "backend_options": options,
        "backend_versions": versions, "gemm_policy_version": GEMM_POLICY_VERSION,
        "python_source_sha256": python_source_digest(), "cpp_source_sha256": source_digest(),
        "optimizer_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "torch": str(torch.__version__), "triton": triton.__version__,
        "cuda_build": torch.version.cuda,
        "compute_capability": list(torch.cuda.get_device_capability(example_inputs[0].device)),
    }
    key = stable_hash(identity)
    root = Path(artifact_root) if artifact_root is not None else ROOT / ".cache" / "tensor_compiler"
    directory = root.resolve() / backend_target / key
    memory_key = (key, str(root.resolve()))
    with _CACHE_LOCK:
        if cache and memory_key in _CACHE:
            _HITS += 1
            return _CACHE[memory_key]
        _MISSES += 1
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "graph.json").write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        manifest = directory / "cache_manifest.json"
        schedule_file = directory / "ir" / "schedule.json"
        disk_hit = False
        if cache and manifest.is_file() and schedule_file.is_file():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if previous.get("identity") != identity or previous.get("schedule_sha256") != hashlib.sha256(schedule_file.read_bytes()).hexdigest():
                raise CompileError("compiler disk-cache integrity mismatch")
            schedule = validate_schedule(json.loads(schedule_file.read_text(encoding="utf-8")))
            metadata = json.loads((directory / "ir" / "optimization.json").read_text(encoding="utf-8"))
            disk_hit = True
        else:
            schedule, metadata = optimize_graph(graph, directory / "ir", fusion=fusion)
        compilation = {
            **metadata, "cache_key": key, "disk_artifact_reused": disk_hit, "identity": identity,
            "frontend_graph": str(directory / "graph.json"), "artifact_directory": str(directory),
            "eager_fallback": False, "backend_target": backend_target, "backend_options": options,
            "host_compile_scope": (
                "FX/MLIR/source construction; first Triton device JIT occurs on execution"
                if backend_target == "triton" else
                "FX/MLIR/TileLang construction and device compilation; first execution recorded separately"
            ),
        }
        with torch.cuda.device(example_inputs[0].device):
            program = CompiledProgram(schedule, directory, compilation=compilation,
                                      backend_target=backend_target, backend_options=options,
                                      reuse_buffers=reuse_buffers)
        program.compilation["frontend_mlir_codegen_wall_seconds"] = time.perf_counter() - start
        manifest.write_text(json.dumps({"identity": identity, "schedule_sha256": hashlib.sha256(schedule_file.read_bytes()).hexdigest()}, indent=2) + "\n", encoding="utf-8")
        if cache:
            _CACHE[memory_key] = program
        return program
