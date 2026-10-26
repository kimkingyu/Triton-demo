"""后端执行适配；公共 runtime 不依赖某一种 DSL 的 launch/产物 API。"""

import hashlib
import importlib.metadata
from pathlib import Path

from .contract import CompileError, require
from .gemm_schedule import normalize_gemm_options


TARGETS = ("triton", "tilelang")


def validate_backend(target, options=None):
    if type(target) is not str or target not in TARGETS:
        raise CompileError(f"backend_target must be one of {TARGETS}, got {target!r}")
    return target, normalize_gemm_options(options)


def dependency_versions(target):
    """只读 distribution metadata；缺少可选依赖不能回退到另一后端。"""
    packages = ["triton"]
    if target == "tilelang":
        packages += ["tilelang", "apache-tvm-ffi", "torch-c-dlpack-ext",
                     "nvidia-cuda-nvcc", "nvidia-cuda-cccl", "nvidia-cuda-crt",
                     "nvidia-nvvm", "nvidia-cuda-nvrtc"]
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            if name in ("tilelang", "apache-tvm-ffi", "torch-c-dlpack-ext", "triton"):
                raise CompileError(
                    f"{target} backend dependency {name!r} is missing; "
                    "select the documented environment with KERNEL_LAB_PYTHON; no fallback is used"
                ) from error
            # A host CUDA toolkit is also supported; absence of a pip toolkit
            # does not mean that the device compiler is absent.
            versions[name] = None
    return versions


def save_artifact(directory, filename, content):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    path = directory / filename
    path.write_bytes(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


class TritonExecution:
    target = "triton"

    def __init__(self, options):
        self.options = dict(options)

    def load(self, schedule, unit, directory):
        from .codegen import load_generated_unit

        return load_generated_unit(schedule, unit, directory, options=self.options)

    def launch(self, unit, arguments, outputs):
        unit.last_compiled = unit.kernel[unit.grid](
            *arguments, *outputs, **unit.launch_options
        )

    def export(self, unit, directory):
        require(unit.last_compiled is not None, "program must execute before exporting compiled artifacts")
        compiled = unit.last_compiled
        files = {"source": save_artifact(directory, "generated.py", unit.source)}
        for stage, text in compiled.asm.items():
            if stage in ("ttir", "ttgir", "llir", "ptx", "cubin"):
                files[stage] = save_artifact(directory, "kernel." + stage, text)
        metadata = getattr(compiled, "metadata", None)
        return {
            "files": files,
            "resources": {
                "shared_memory_bytes": getattr(metadata, "shared", None),
                "n_regs_driver_reported": getattr(compiled, "n_regs", None),
                "n_spills_driver_reported": getattr(compiled, "n_spills", None),
            },
            "resource_scope": "compiler/driver reported fields, not measured bandwidth or occupancy",
        }


class TileLangExecution:
    target = "tilelang"

    def __init__(self, options):
        self.options = dict(options)

    def load(self, schedule, unit, directory):
        # TileLang remains optional for every default Triton entry point.
        from .tilelang_codegen import load_generated_unit

        return load_generated_unit(schedule, unit, directory, options=self.options)

    def launch(self, unit, arguments, outputs):
        unit.launch(arguments, outputs)

    def export(self, unit, directory):
        require(unit.last_compiled is not None, "program must execute before exporting compiled artifacts")
        exported = unit.export_artifacts(directory)
        require(isinstance(exported, dict) and isinstance(exported.get("files"), dict),
                "TileLang exporter did not return real compiled files")
        # Always hash the exact generated source consumed by this runtime.
        exported["files"]["source"] = save_artifact(directory, "generated.py", unit.source)
        return exported


def execution_backend(target, options=None):
    target, options = validate_backend(target, options)
    return (TritonExecution if target == "triton" else TileLangExecution)(options)
