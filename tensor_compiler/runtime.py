"""已编译静态图的 GPU 调度器：只做 guards、分配和生成核函数发射。"""

import hashlib
import json
from pathlib import Path
import shutil

import torch

from .contract import GuardError, require, validate_schedule
from .execution import execution_backend, validate_backend
from .gemm_schedule import plan_gemm_schedule

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


class CompiledProgram:
    def __init__(self, schedule, artifact_directory, *, compilation=None,
                 backend_target="triton", backend_options=None):
        validate_schedule(schedule)
        self.schedule = json.loads(json.dumps(schedule))
        self.artifact_directory = Path(artifact_directory)
        self.compilation = compilation or {}
        self.backend_target, self.backend_options = validate_backend(backend_target, backend_options)
        self.compilation["gemm_plan"] = plan_gemm_schedule(self.schedule, self.backend_options)
        self.execution = execution_backend(self.backend_target, self.backend_options)
        self.value_types = {value["id"]: value for value in self.schedule["inputs"] + self.schedule["nodes"]}
        self.units = [self.execution.load(self.schedule, unit, self.artifact_directory / "generated")
                      for unit in self.schedule["units"]]
        self.last_launch_count = 0
        self.last_launch_trace = []
        self.call_count = 0

    @property
    def kernel_count(self):
        """静态可执行调度单元数，不是硬件动态指令计数。"""
        return len(self.units)

    @property
    def materialized_tensor_count(self):
        return sum(len(unit.output_ids) for unit in self.units)

    @property
    def materialized_bytes(self):
        import math
        sizes = {"float16": 2, "bfloat16": 2, "float32": 4}
        return sum(math.prod(self.value_types[name]["shape"]) * sizes[self.value_types[name]["dtype"]]
                   for unit in self.units for name in unit.output_ids)

    def _guard(self, inputs):
        if torch.is_autocast_enabled("cuda"):
            raise GuardError("autocast is unsupported; compiled dtypes must remain explicit")
        if len(inputs) != len(self.schedule["inputs"]):
            raise GuardError("tensor input count changed")
        from torch._subclasses.fake_tensor import FakeTensor

        for tensor, expected in zip(inputs, self.schedule["inputs"], strict=True):
            if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or isinstance(tensor, FakeTensor):
                raise GuardError("compiled program requires real CUDA tensor storage")
            if tensor.is_neg() or tensor.is_conj():
                raise GuardError("lazy negative/conjugate tensor views are unsupported")
            actual = (list(tensor.shape), list(tensor.stride()), str(tensor.dtype).removeprefix("torch."), str(tensor.device), tensor.requires_grad)
            wanted = (expected["shape"], expected["strides"], expected["dtype"], expected.get("device", "cuda:0"), False)
            if actual != wanted:
                raise GuardError(f"input {expected['id']} metadata changed: got {actual}, expected {wanted}")

    def __call__(self, *inputs):
        self._guard(inputs)
        values = {spec["id"]: value for spec, value in zip(self.schedule["inputs"], inputs, strict=True)}
        self.last_launch_count = 0
        self.last_launch_trace = []
        with torch.cuda.device(inputs[0].device):
            for generated in self.units:
                arguments = [values[name] for name in generated.tensor_inputs]
                outputs = []
                for name in generated.output_ids:
                    meta = self.value_types[name]
                    result = torch.empty(meta["shape"], dtype=DTYPES[meta["dtype"]], device=inputs[0].device)
                    values[name] = result
                    outputs.append(result)
                self.execution.launch(generated, arguments, outputs)
                self.last_launch_count += 1
                self.last_launch_trace.append({"unit": generated.unit["id"], "kind": generated.unit["kind"], "grid": list(generated.grid),
                                               "backend_target": self.backend_target, "source": str(generated.source_path),
                                               "gemm_decision": generated.gemm_decision,
                                               "scope": "host dispatcher call, not hardware counter"})
        self.call_count += 1
        outputs = tuple(values[name] for name in self.schedule["outputs"])
        return outputs[0] if self.schedule["output_kind"] == "tensor" else outputs

    def export_artifacts(self, destination):
        """必须先真实执行；后端分别导出实际可得的产物。"""
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        report = {
            "scope": f"static compiler schedule and actual {self.backend_target} compilation artifacts, not hardware profiling",
            "backend_target": self.backend_target, "backend_options": self.backend_options,
            "kernel_count": self.kernel_count, "last_host_dispatch_count": self.last_launch_count,
            "materialized_tensor_count": self.materialized_tensor_count, "logical_materialized_bytes": self.materialized_bytes,
            "compilation": self.compilation, "units": [], "compiler_ir_files": {},
        }
        (destination / "schedule.json").write_text(json.dumps(self.schedule, indent=2) + "\n", encoding="utf-8")
        origin = self.compilation.get("artifact_directory")
        if origin is not None:
            origin = Path(origin)
            for path in [origin / "graph.json", *(origin / "ir").rglob("*")]:
                if not path.is_file():
                    continue
                relative = path.relative_to(origin)
                target = destination / "compiler_ir" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                report["compiler_ir_files"][relative.as_posix()] = {
                    "path": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "bytes": target.stat().st_size,
                }
        for unit in self.units:
            require(unit.last_compiled is not None, "program must execute before exporting compiled artifacts")
            directory = destination / unit.unit["id"]
            directory.mkdir(exist_ok=True)
            exported = self.execution.export(unit, directory)
            report["units"].append({
                **exported, "id": unit.unit["id"], "kind": unit.unit["kind"],
                "backend_target": self.backend_target, "grid": list(unit.grid), "options": unit.launch_options,
                "gemm_decision": unit.gemm_decision,
            })
        (destination / "compiled_artifacts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
