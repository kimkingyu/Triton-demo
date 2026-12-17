"""已编译静态图的 GPU 调度器：只做 guards、分配和生成核函数发射。"""

import copy
import hashlib
import json
from pathlib import Path
import shutil

import torch

from .contract import GuardError, require
from .execution import execution_backend, save_artifact, validate_backend
from .gemm_schedule import plan_gemm_schedule
from .memory_plan import plan_memory

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


class CompiledProgram:
    def __init__(self, schedule, artifact_directory, *, compilation=None,
                 backend_target="triton", backend_options=None, reuse_buffers=False, cuda_rmsnorm=False):
        # The planner validates before code generation or device allocation.
        self._memory_plan = plan_memory(schedule, reuse_buffers=reuse_buffers)
        self._reuse_buffers = reuse_buffers
        self._schedule = copy.deepcopy(schedule)
        self.schedule = copy.deepcopy(self._schedule)
        self._input_specs = tuple(copy.deepcopy(self._schedule["inputs"]))
        self._output_ids = tuple(self._schedule["outputs"])
        self._output_kind = self._schedule["output_kind"]
        self.artifact_directory = Path(artifact_directory)
        self.compilation = copy.deepcopy(compilation or {})
        self.backend_target, self.backend_options = validate_backend(backend_target, backend_options)
        self.compilation["gemm_plan"] = plan_gemm_schedule(self._schedule, self.backend_options)
        self.cuda_rmsnorm = cuda_rmsnorm
        self.compilation["cuda_rmsnorm"] = cuda_rmsnorm
        self.compilation["reuse_buffers"] = self.reuse_buffers
        self.compilation["memory_plan"] = self.memory_plan
        self.execution = execution_backend(self.backend_target, self.backend_options)
        self.value_types = {value["id"]: copy.deepcopy(value)
                            for value in self._schedule["inputs"] + self._schedule["nodes"]}
        constants = {node["id"] for node in self._schedule["nodes"] if node["op"] == "constant"}
        self._bindings = tuple(
            (unit["id"], tuple(name for name in unit["inputs"] if name not in constants),
             tuple(unit["outputs"])) for unit in self._schedule["units"]
        )
        self._value_slots = dict(self._memory_plan["value_to_slot"])
        self._slot_specs = {slot["id"]: (tuple(slot["shape"]), DTYPES[slot["dtype"]], slot["bytes"])
                            for slot in self._memory_plan["slots"]}
        codegen_schedule = copy.deepcopy(self._schedule)
        self.units = [self.execution.load(codegen_schedule, unit, self.artifact_directory / "generated")
                      for unit in codegen_schedule["units"]]
        self._validate_bindings()
        self.last_launch_count = 0
        self.last_launch_trace = []
        self.last_allocation_count = 0
        self.last_allocation_trace = []
        self.call_count = 0

    @property
    def reuse_buffers(self):
        return self._reuse_buffers

    @property
    def memory_plan(self):
        """Return metadata only; callers cannot mutate the execution plan."""
        return copy.deepcopy(self._memory_plan)

    @property
    def planned_allocation_count(self):
        return self._memory_plan["planned_allocation_count"]

    @property
    def planned_allocation_bytes(self):
        """Sum of per-call slot sizes, not measured device memory usage."""
        return self._memory_plan["planned_allocation_bytes"]

    @property
    def kernel_count(self):
        """静态可执行调度单元数，不是硬件动态指令计数。"""
        return len(self._bindings)

    @property
    def materialized_tensor_count(self):
        return self._memory_plan["logical_materialized_tensor_count"]

    @property
    def materialized_bytes(self):
        """Logical materialized outputs, unchanged by slot reuse."""
        return self._memory_plan["logical_materialized_bytes"]

    def _validate_bindings(self):
        """Fail before launch if a mutable generated ABI no longer fits the plan."""
        require(len(self.units) == len(self._bindings), "generated unit count differs from memory plan")
        for generated, (unit_id, input_ids, output_ids) in zip(self.units, self._bindings, strict=True):
            unit = getattr(generated, "unit", None)
            actual_inputs = getattr(generated, "tensor_inputs", None)
            actual_outputs = getattr(generated, "output_ids", None)
            require(isinstance(unit, dict) and unit.get("id") == unit_id,
                    "generated unit order/ID differs from memory plan")
            require(isinstance(actual_inputs, (list, tuple)) and tuple(actual_inputs) == input_ids,
                    "generated tensor_inputs differ from memory plan")
            require(isinstance(actual_outputs, (list, tuple)) and tuple(actual_outputs) == output_ids,
                    "generated output_ids differ from memory plan")

    def _guard(self, inputs):
        if torch.is_autocast_enabled("cuda"):
            raise GuardError("autocast is unsupported; compiled dtypes must remain explicit")
        if len(inputs) != len(self._input_specs):
            raise GuardError("tensor input count changed")
        from torch._subclasses.fake_tensor import FakeTensor

        for tensor, expected in zip(inputs, self._input_specs, strict=True):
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
        self._validate_bindings()
        values = {spec["id"]: value for spec, value in zip(self._input_specs, inputs, strict=True)}
        # Never retain these tensors on the program or across separate calls.
        slot_tensors = {}
        self.last_launch_count = 0
        self.last_launch_trace = []
        self.last_allocation_count = 0
        self.last_allocation_trace = []
        with torch.cuda.device(inputs[0].device):
            for generated, (_, input_ids, output_ids) in zip(self.units, self._bindings, strict=True):
                arguments = [values[name] for name in input_ids]
                outputs = []
                output_slots = []
                for name in output_ids:
                    slot = self._value_slots[name]
                    if slot not in slot_tensors:
                        shape, dtype, nbytes = self._slot_specs[slot]
                        slot_tensors[slot] = torch.empty(shape, dtype=dtype, device=inputs[0].device)
                        self.last_allocation_count += 1
                        self.last_allocation_trace.append({"slot": slot, "value": name, "bytes": nbytes})
                    result = slot_tensors[slot]
                    values[name] = result
                    outputs.append(result)
                    output_slots.append(slot)
                dispatch_target = self.backend_target
                grid, source = list(generated.grid), str(generated.source_path)
                fallback_reason = None
                if self.cuda_rmsnorm and generated.unit["kind"] == "rms_norm":
                    from . import cuda_rmsnorm
                    eps = self.value_types[generated.unit["nodes"][0]]["attrs"]["eps"]
                    fallback_reason = cuda_rmsnorm.unsupported_reason(arguments, outputs, eps)
                    if fallback_reason is None:
                        grid = cuda_rmsnorm.launch(arguments, outputs, eps)
                        dispatch_target = "cuda_rmsnorm"
                        source = str(Path(cuda_rmsnorm.__file__).with_name("cuda_rmsnorm_kernel.cu"))
                if dispatch_target == self.backend_target:
                    self.execution.launch(generated, arguments, outputs)
                self.last_launch_count += 1
                self.last_launch_trace.append({"unit": generated.unit["id"], "kind": generated.unit["kind"], "grid": grid,
                                               "backend_target": self.backend_target, "source": source,
                                               "dispatch_target": dispatch_target, "fallback_reason": fallback_reason,
                                               "gemm_decision": generated.gemm_decision, "output_slots": output_slots,
                                               "scope": "host dispatcher call, not hardware counter"})
        self.call_count += 1
        outputs = tuple(values[name] for name in self._output_ids)
        return outputs[0] if self._output_kind == "tensor" else outputs

    def export_artifacts(self, destination):
        """必须先真实执行；后端分别导出实际可得的产物。"""
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        plan = self.memory_plan
        plan_file = save_artifact(destination, "memory_plan.json", json.dumps(plan, indent=2) + "\n")
        report = {
            "scope": "static compiler schedule and compilation artifacts from the last executed paths, not hardware profiling",
            "backend_target": self.backend_target, "backend_options": self.backend_options,
            "kernel_count": self.kernel_count, "last_host_dispatch_count": self.last_launch_count,
            "materialized_tensor_count": self.materialized_tensor_count, "logical_materialized_bytes": self.materialized_bytes,
            "memory_plan": plan, "memory_plan_file": plan_file,
            "last_runtime_allocation_count": self.last_allocation_count,
            "allocation_count_scope": "per-call torch.empty operations issued by this runtime, not cudaMalloc or total backend allocations",
            "compilation": self.compilation, "units": [], "compiler_ir_files": {},
        }
        (destination / "schedule.json").write_text(json.dumps(self._schedule, indent=2) + "\n", encoding="utf-8")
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
        require(len(self.last_launch_trace) == len(self.units),
                "program must execute before exporting compiled artifacts")
        for unit, trace in zip(self.units, self.last_launch_trace, strict=True):
            directory = destination / unit.unit["id"]
            directory.mkdir(exist_ok=True)
            if trace["dispatch_target"] == "cuda_rmsnorm":
                from . import cuda_rmsnorm
                exported = cuda_rmsnorm.export(directory)
                options = {"threads_per_block": 256}
            else:
                exported = self.execution.export(unit, directory)
                options = unit.launch_options
            report["units"].append({
                **exported, "id": unit.unit["id"], "kind": unit.unit["kind"],
                "backend_target": self.backend_target, "grid": trace["grid"], "options": options,
                "dispatch_target": trace["dispatch_target"], "fallback_reason": trace["fallback_reason"],
                "gemm_decision": unit.gemm_decision,
            })
        (destination / "compiled_artifacts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
