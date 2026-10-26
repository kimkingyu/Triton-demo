"""运行真正的 FX/MLIR20/Triton 端到端验收并保存编译产物，不做性能宣称。"""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import triton

from tensor_compiler import compile_program, make_backend
from tensor_compiler.frontend import capture_graph
from tensor_compiler.interpreter import interpret_graph
from tensor_compiler.workloads import WORKLOADS, benchmark_cases, make_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *WORKLOADS], default="all")
    args = parser.parse_args()
    label = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
    directory = ROOT / "results" / "compiler_demo" / label
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    cases = [case for case in benchmark_cases() if args.case in ("all", case["name"])]
    report = {"scope": "Compiler capability/semantic/actual compilation artifact verification, not a latency benchmark",
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "triton": triton.__version__,
              "plan": cases, "cases": [], "completed": False, "passed": False}
    target = directory / "demo.json"

    def save():
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    with torch.inference_mode():
        for index, case in enumerate(cases):
            fn = WORKLOADS[case["name"]]
            inputs = make_inputs(case, seed=2027 + index)
            expected = fn(*inputs)
            tolerance = {"rtol": 1e-5, "atol": 1e-6} if case["dtype"] == "float32" else ({"rtol": 2e-3, "atol": 2e-3} if case["dtype"] == "float16" else {"rtol": 2e-2, "atol": 2e-2})
            graph = capture_graph(fn, inputs)
            torch.testing.assert_close(interpret_graph(graph, inputs), expected, rtol=0, atol=0)
            entry = {**case, "seed": 2027 + index, "tolerance": tolerance, "implementations": {}}
            report["cases"].append(entry)
            case_dir = directory / f"{index:02d}_{case['name']}_{case['dtype']}"
            for fusion in (False, True):
                program = compile_program(fn, inputs, fusion=fusion)
                output = program(*inputs)
                torch.testing.assert_close(output, expected, **tolerance)
                proof = program.export_artifacts(case_dir / ("fusion_on" if fusion else "fusion_off"))
                error = (output.float() - expected.float()).abs().max().item()
                entry["implementations"]["fusion_on" if fusion else "fusion_off"] = {
                    "correctness_passed": True, "max_abs_error": error, "kernel_count": program.kernel_count,
                    "actual_host_dispatch_count": program.last_launch_count,
                    "logical_materialized_bytes": program.materialized_bytes, "artifact": str(case_dir / ("fusion_on" if fusion else "fusion_off") / "compiled_artifacts.json")}
            backend = make_backend()
            compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            output = compiled(*inputs)
            torch.testing.assert_close(output, expected, **tolerance)
            entry["torch_compile"] = {"correctness_passed": True, "backend_invocations": backend.compilation_count,
                                      "kernel_count": backend.programs[-1].kernel_count, "eager_fallback": False}
            entry["passed"] = True
            save()
            print(f"{case['name']} {case['dtype']}: correctness PASS, kernels {entry['implementations']['fusion_off']['kernel_count']} -> {entry['implementations']['fusion_on']['kernel_count']}, torch.compile backend PASS", flush=True)
    source_paths = [*sorted((ROOT / "tensor_compiler").glob("*.py")), *sorted((ROOT / "compiler").glob("*.cpp")), *sorted((ROOT / "compiler").glob("*.td")), ROOT / "compiler/CMakeLists.txt", Path(__file__)]
    report["source_sha256"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    report["completed"] = True
    report["passed"] = all(case["passed"] for case in report["cases"])
    save()
    print("Saved:", target, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
