"""Demonstrate per-call buffer reuse, not latency or whole-device memory savings.

Run explicitly with --backend triton or --backend tilelang. Each run writes a
new results/memory_planning/<UTC+uuid> directory; previous results stay intact.
The measured peak is scoped to PyTorch's CUDA allocator, not allocations owned
by external libraries, CUDA context memory, cudaMalloc counts, or GPU traffic.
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

from tensor_compiler import compile_program


ROOT = Path(__file__).resolve().parents[1]
SHAPE = (256, 1024)
WARMUP_CALLS = 3


def four_unit_chain(x):
    a = x + 1.0
    b = a * 0.5
    c = torch.relu(b)
    return c + 0.25


def _measure_and_check(program, x, record):
    # Warm JIT/runtime state separately for each switch. No warm-up result is
    # kept alive during measurement, nor is the other switch's output retained.
    for _ in range(WARMUP_CALLS):
        warm_output = program(x)
        del warm_output
    torch.cuda.synchronize(x.device)
    baseline = torch.cuda.memory_allocated(x.device)
    torch.cuda.reset_peak_memory_stats(x.device)
    actual = program(x)
    torch.cuda.synchronize(x.device)
    peak = torch.cuda.max_memory_allocated(x.device)
    end = torch.cuda.memory_allocated(x.device)
    record.update({
        "kernel_count": program.kernel_count,
        "last_host_dispatch_count": program.last_launch_count,
        "logical_materialized_tensor_count": program.materialized_tensor_count,
        "logical_materialized_bytes": program.materialized_bytes,
        "planned_allocation_count": program.planned_allocation_count,
        "planned_allocation_bytes": program.planned_allocation_bytes,
        "last_runtime_allocation_count": program.last_allocation_count,
        "last_runtime_allocation_trace": program.last_allocation_trace,
        "memory_plan": program.memory_plan,
        "pytorch_allocator": {
            "baseline_allocated_bytes": baseline,
            "peak_allocated_bytes": peak,
            "incremental_peak_allocated_bytes": peak - baseline,
            "end_allocated_bytes": end,
            "retained_measured_output_count": 1,
            "scope": "PyTorch CUDA allocator only; external allocations are not included",
        },
    })
    # Eager comparison (and artifact export by the caller) happens only after
    # sampling the peak. The reference output cannot contaminate that sample.
    expected = four_unit_chain(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    del expected, actual
    count = 3 if program.reuse_buffers else 4
    if program.kernel_count != 4 or program.last_launch_count != 4:
        raise AssertionError("the fixed unfused graph must execute exactly four units")
    if program.materialized_tensor_count != 4:
        raise AssertionError("logical materialization must remain four tensors")
    if program.planned_allocation_count != count or program.last_allocation_count != count:
        raise AssertionError(f"expected {count} planned and runtime torch.empty allocations")
    record["correctness_passed"] = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("triton", "tilelang"), required=True)
    args = parser.parse_args(argv)
    label = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex
    results_root = (ROOT / "results").resolve()
    output_root = (results_root / "memory_planning").resolve()
    if not output_root.is_relative_to(results_root):
        raise ValueError("memory planning results must stay inside the project results directory")
    directory = output_root / label
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "demo.json"
    report = {
        "passed": False,
        "backend": args.backend,
        "scope": "fixed correctness/allocation demonstration; no latency or speedup claim",
        "allocation_count_scope": "runtime torch.empty calls per invocation, not cudaMalloc calls",
        "allocator_scope": "incremental peak bytes tracked by the PyTorch CUDA allocator, not total device memory",
        "directory": str(directory),
        "shape": list(SHAPE),
        "dtype": "float32",
        "fusion": False,
        "warmup_calls_per_case": WARMUP_CALLS,
        "tolerance": {"rtol": 1e-5, "atol": 1e-6},
        "cases": [],
    }
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("a real CUDA GPU and the selected backend environment are required")
        with torch.no_grad():
            generator = torch.Generator(device="cuda").manual_seed(2027)
            x = torch.randn(SHAPE, dtype=torch.float32, device="cuda", generator=generator)
            for reuse in (False, True):
                name = "reuse_on" if reuse else "reuse_off"
                case = {"name": name, "reuse_buffers": reuse, "correctness_passed": False}
                report["cases"].append(case)
                program = compile_program(four_unit_chain, (x,), backend_target=args.backend,
                                          fusion=False, reuse_buffers=reuse,
                                          artifact_root=directory / "compiler_cache")
                _measure_and_check(program, x, case)
                case["artifacts"] = program.export_artifacts(directory / name)
            off, on = report["cases"]
            report["comparison"] = {
                "runtime_allocation_counts": [off["last_runtime_allocation_count"],
                                              on["last_runtime_allocation_count"]],
                "planned_allocation_counts": [off["planned_allocation_count"],
                                              on["planned_allocation_count"]],
                "pytorch_incremental_peak_difference_bytes": (
                    off["pytorch_allocator"]["incremental_peak_allocated_bytes"]
                    - on["pytorch_allocator"]["incremental_peak_allocated_bytes"]
                ),
                "note": "peak difference may be zero or negative; it is not a speedup or whole-device claim",
            }
        report["passed"] = True
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(json.dumps({"report": str(path), "backend": args.backend, "passed": report["passed"],
                          "runtime_allocation_counts": [case.get("last_runtime_allocation_count")
                                                        for case in report["cases"]]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
