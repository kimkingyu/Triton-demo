"""独立 MLIR20 进程边界；不向 Triton/Python 加载 MLIR20 动态库。"""

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .contract import ToolchainError, validate_graph, validate_schedule

ROOT = Path(__file__).resolve().parents[1]


def source_digest():
    files = sorted(path for path in (ROOT / "compiler").rglob("*") if path.is_file() and path.suffix in (".cpp", ".h", ".td", ".txt", ".cmake"))
    if not files:
        raise ToolchainError("compiler C++ sources are missing")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _command(command, logfile, timeout):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    logfile.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode:
        raise ToolchainError(f"command failed ({result.returncode}): {command}\n{result.stderr[-6000:]}")
    return result


def ensure_tool():
    build = ROOT / ".build" / "tensor_compiler"
    build.mkdir(parents=True, exist_ok=True)
    binary, manifest = build / "tcg-opt", build / "toolchain_manifest.json"
    with (build / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        digest = source_digest()
        if binary.is_file() and manifest.is_file():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if previous.get("source_sha256") == digest and previous.get("binary_sha256") == hashlib.sha256(binary.read_bytes()).hexdigest():
                return binary
        command = ["cmake", "-S", str(ROOT / "compiler"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                   "-DCMAKE_CXX_COMPILER=/usr/bin/g++", "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG",
                   "-DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir", "-DLLVM_DIR=/usr/lib/llvm-20/lib/cmake/llvm"]
        if not (build / "CMakeCache.txt").exists():
            command += ["-G", "Ninja"]
        _command(command, build / "configure.log", 180)
        _command(["cmake", "--build", str(build), "--target", "tcg-opt", "--parallel", "2"], build / "build.log", 300)
        if not binary.is_file():
            raise ToolchainError("CMake completed without the expected tcg-opt executable")
        manifest.write_text(json.dumps({"scope": "standalone MLIR20 binary; no libtriton plugin loaded", "source_sha256": digest,
                                        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "configure_command": command}, indent=2) + "\n", encoding="utf-8")
        return binary


def optimize_graph(graph, directory, *, fusion):
    from .mlir import emit_mlir

    validate_graph(graph)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    binary = ensure_tool()
    input_path, output_path, schedule_path = directory / "input.mlir", directory / "optimized.mlir", directory / "schedule.json"
    input_path.write_text(emit_mlir(graph), encoding="utf-8")
    command = [str(binary), str(input_path), "--output", str(output_path), "--json-output", str(schedule_path),
               "--dump-dir", str(directory / "passes"), "--fusion", "on" if fusion else "off"]
    start = time.perf_counter()
    result = _command(command, directory / "optimizer.log", 60)
    elapsed = time.perf_counter() - start
    if not output_path.is_file() or not schedule_path.is_file():
        raise ToolchainError("optimizer did not export both optimized MLIR and a schedule")
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    validate_schedule(schedule)
    metadata = {"tool": str(binary), "tool_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "fusion": fusion,
                "optimizer_wall_seconds": elapsed, "scope": "host optimizer subprocess wall time, not GPU latency",
                "command": command, "stdout": result.stdout, "input_mlir": str(input_path), "optimized_mlir": str(output_path), "schedule": str(schedule_path)}
    (directory / "optimization.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return schedule, metadata
