"""Small real dual-backend demo: FX -> MLIR -> generated code -> GPU checks.

This tool is a correctness/provenance demonstration, not a latency benchmark.
It always creates a new result directory and never overwrites old experiments.
"""

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tensor_compiler import compile_program, make_backend
from tools.compiler_benchmark import TOLERANCES, _check, _tensor_hash
from tools.dual_backend_benchmark import make_inputs, workload

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--case", choices=("matmul", "ffn", "all"), default="all")
    args = parser.parse_args(argv)
    label = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex[:8]
    directory = ROOT / "results" / "dual_backend_demo" / label
    directory.mkdir(parents=True, exist_ok=False)
    report = {"scope": "real compiler/GPU correctness and provenance demo, not benchmark or full model",
              "directory": str(directory), "dtype": args.dtype, "tolerance": TOLERANCES[args.dtype],
              "passed": False, "cases": []}
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    cases = [("matmul", [37, 257, 193]), ("ffn", [3, 17, 31])]
    try:
        with torch.no_grad():
            for name, dimensions in cases:
                if args.case not in (name, "all"):
                    continue
                case = {"name": name, "dtype": args.dtype, "dimensions": dimensions}
                inputs = make_inputs(case, seed=2027)
                fn = workload(name)
                expected = fn(*inputs)
                record = {"case": case, "fx_graph": str(torch.fx.symbolic_trace(fn).graph),
                          "input_sha256": [_tensor_hash(t) for t in inputs], "methods": {}}
                report["cases"].append(record)
                for target in ("triton", "tilelang"):
                    for fusion in (False, True):
                        method = target + ("_on" if fusion else "_off")
                        program = compile_program(fn, inputs, backend_target=target, fusion=fusion,
                                                  artifact_root=directory / "compiler_cache")
                        actual = program(*inputs)
                        result = {"correctness": _check(actual, expected, args.dtype),
                                  "kernel_count": program.kernel_count, "launch_trace": program.last_launch_trace,
                                  "artifacts": program.export_artifacts(directory / name / method),
                                  "optimized_schedule": program.schedule}
                        record["methods"][method] = result
                    backend = make_backend(backend_target=target, artifact_root=directory / "compiler_cache")
                    torch._dynamo.reset()
                    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
                    record[target + "_torch_compile"] = _check(compiled(*inputs), expected, args.dtype)
                assert record["methods"]["triton_on"]["optimized_schedule"] == record["methods"]["tilelang_on"]["optimized_schedule"]
                assert record["input_sha256"] == [_tensor_hash(t) for t in inputs]
                print(name, {name: value["kernel_count"] for name, value in record["methods"].items()}, flush=True)
        report["passed"] = True
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        path = directory / "demo.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("Saved:", path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
