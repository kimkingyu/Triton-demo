"""Preregistered serial fresh-process compiler ablation; no automatic tuning.

Run only after the source tree is frozen. CUDA Graph replay is a warmed GPU
interval, not Python request latency, pure JIT time, or hardware memory traffic.
Helpers remain standard-library-only so protocol auditing needs no GPU imports.
"""

import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("eager", "fusion_off", "fusion_on", "inductor")
REQUIRED = METHODS[:3]
WORKER_TIMEOUT_SECONDS = 900
SETTINGS = {"rounds": 3, "samples": 20, "calls_per_replay": 16, "warmup": 5,
            "replay_warmup": 3}
TOLERANCES = {"float32": {"rtol": 1e-5, "atol": 1e-6},
              "float16": {"rtol": 2e-3, "atol": 2e-3},
              "bfloat16": {"rtol": 2e-2, "atol": 2e-2}}
INDUCTOR_OPTIONS = {"max_autotune": False, "max_autotune_gemm": False,
                    "triton.cudagraphs": False}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_hashes(root=ROOT):
    root = Path(root)
    paths = set()
    for folder in ("tensor_compiler", "compiler"):
        paths.update(path for path in (root / folder).rglob("*")
                     if path.is_file() and path.suffix in {".py", ".cpp", ".h", ".td", ".txt", ".cmake"})
    for name in ("tools/compiler_benchmark.py", "kernel_lab/measurement.py", "run.sh",
                 "pyproject.toml", "requirements.lock.txt", ".build/tensor_compiler/tcg-opt"):
        path = root / name
        if path.is_file():
            paths.add(path)
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def assert_frozen(expected, root=ROOT):
    actual = source_hashes(root)
    if actual != expected:
        changed = sorted(name for name in actual.keys() | expected.keys()
                         if actual.get(name) != expected.get(name))
        raise RuntimeError(f"source/tool hash drift; measurement invalid: {changed}")
    return actual


def make_protocol(cases, repeats, pinned, *, cohort_id, parent_pid):
    require(type(repeats) is int and 2 <= repeats <= 5, "repeats must be an integer in 2..5")
    require(len(cases) == 10, "the fixed workload suite must have exactly ten cases")
    runs = []
    for rep in range(repeats):
        seed = 4321 + 10000 * rep
        rng = random.Random(seed)
        prepared = []
        for index, case in enumerate(cases):
            preparation_order = list(METHODS)
            rng.shuffle(preparation_order)
            rounds = []
            for _ in range(SETTINGS["rounds"]):
                order = list(METHODS)
                rng.shuffle(order)
                rounds.append(order)
            prepared.append({"index": index, "case": case, "input_seed": 2027 + index,
                             "preparation_order": preparation_order, "round_orders": rounds})
        runs.append({"name": f"rep{rep + 1:02d}", "repeat_index": rep, "order_seed": seed,
                     "cases": prepared, "status": "pending"})
    return {"schema_version": 1, "cohort_id": cohort_id, "registered_at_utc": utc_now(),
            "parent_pid": parent_pid, "python": sys.executable, "repeats": repeats,
            "worker_timeout_seconds": WORKER_TIMEOUT_SECONDS,
            "settings": dict(SETTINGS), "tolerances": TOLERANCES,
            "methods": list(METHODS), "required_methods": list(REQUIRED),
            "inductor": {"fullgraph": True, "dynamic": False, "options": INDUCTOR_OPTIONS},
            "pinned_sha256": pinned, "runs": runs,
            "policy": "All runs/cases/failures retained. Serial fresh processes, no retries, sample filtering, tuning, or source edits.",
            "scope": "Warmed CUDA Graph event interval / 16 calls. Process medians are aggregation units; no pooling across processes.",
            "cold_wall_scope": "compile API construction + first execution + CUDA synchronize, not pure JIT; reference eager executes before method preparation",
            "cache_scope": "Fresh per-worker compiler artifacts, Triton and Inductor disk caches; second compile lookup measures in-process hot object cache only. Driver caches may already be warm.",
            "count_scope": "Static own-compiler units, last host dispatch count and logical materialized output bytes; not hardware traffic, dynamic kernels or peak memory"}


def process_statistics(values):
    require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values),
            "process measurements must be finite and positive")
    return {"n_processes": len(values), "median": statistics.median(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def validate_worker(report, run, protocol, *, pid):
    require(report.get("completed") is True, "incomplete worker")
    require(report["process"]["pid"] == pid, "worker PID mismatch")
    require(report["process"]["parent_pid"] == protocol["parent_pid"], "parent PID mismatch")
    require(bool(report["process"].get("uuid")), "missing worker UUID")
    require(report["source_before"] == protocol["pinned_sha256"] == report["source_after"], "worker source drift")
    require(report["settings"] == protocol["settings"], "measurement settings drift")
    require(report["order_seed"] == run["order_seed"], "order seed drift")
    require(len(report["cases"]) == len(run["cases"]), "case count mismatch")
    fingerprints = []
    required_passed = True
    for case, spec in zip(report["cases"], run["cases"], strict=True):
        require(case["spec"] == spec, "worker case/order/seed drift")
        hashes = case.get("input_sha256", [])
        require(bool(hashes) and all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in hashes), "invalid input hashes")
        require(case.get("input_sha256_after") == hashes, "input mutation or missing post-input hash")
        fingerprints.append({"case": spec["case"], "seed": spec["input_seed"], "sha256": hashes})
        require(set(case["methods"]) == set(METHODS), "missing method or unexpected method")
        for method, row in case["methods"].items():
            if row["status"] != "measured":
                require(bool(row.get("error")), "unreported method failure")
                required_passed &= method not in REQUIRED
                continue
            require(row.get("correctness_before", {}).get("passed") is True and row.get("correctness_after", {}).get("passed") is True,
                    "measured method missing pre/post correctness")
            samples = row["samples"]
            require(len(samples) == SETTINGS["rounds"] * SETTINGS["samples"], "raw sample count mismatch")
            require(len({(s["round"], s["sample_index"]) for s in samples}) == len(samples), "duplicate sample")
            for sample in samples:
                r, i = sample["round"], sample["sample_index"]
                require(type(r) is int and type(i) is int and 0 <= r < SETTINGS["rounds"] and 0 <= i < SETTINGS["samples"], "invalid raw sample index")
                require(spec["round_orders"][r][sample["order"]] == method, "raw sample order mismatch")
                require(math.isfinite(sample["graph_ms"]) and sample["graph_ms"] > 0 and sample["per_call_ms"] == sample["graph_ms"] / SETTINGS["calls_per_replay"], "invalid graph/per-call units")
            median = statistics.median(s["per_call_ms"] for s in samples)
            require(math.isclose(median, row["summary"]["median_ms"], rel_tol=1e-12), "sample median mismatch")
            require(row["correctness_before"]["rtol"] == TOLERANCES[spec["case"]["dtype"]]["rtol"]
                    and row["correctness_before"]["atol"] == TOLERANCES[spec["case"]["dtype"]]["atol"], "numerical tolerance drift")
            if method in {"eager", "inductor"}:
                require(row["kernel_count"] is None and row["last_host_dispatch_count"] is None, "unmeasured kernel count must be null")
            else:
                require(type(row["kernel_count"]) is int and row["kernel_count"] > 0
                        and row["last_host_dispatch_count"] == row["kernel_count"], "own-compiler dispatch count mismatch")
                require(row.get("hot_memory_cache_same_object") is True and bool(row.get("artifacts")), "missing executed artifacts/hot-cache verification")
    require(report["passed"] == required_passed, "required-method outcome mismatch")
    return fingerprints


def summarize_reports(reports, expected_processes):
    """One value per process/case/method; ratios are paired within that process."""
    grouped, ratios = defaultdict(list), defaultdict(list)
    for report in reports:
        for case in report.get("cases", []):
            index = case["spec"]["index"]
            for method in METHODS:
                row = case["methods"][method]
                grouped[(index, method)].append({"pid": report["process"]["pid"],
                    "uuid": report["process"]["uuid"], "status": row["status"],
                    "median_ms": row.get("summary", {}).get("median_ms") if row["status"] == "measured" else None,
                    "error": row.get("error")})
            on = case["methods"]["fusion_on"]
            for baseline in ("fusion_off", "eager", "inductor"):
                entries = ratios[(index, baseline + "/fusion_on")]
                first = case["methods"][baseline]
                if on["status"] == first["status"] == "measured":
                    entries.append({"pid": report["process"]["pid"], "uuid": report["process"]["uuid"],
                                    "value": first["summary"]["median_ms"] / on["summary"]["median_ms"]})
    return {"expected_processes": expected_processes, "valid_reports": len(reports),
            "scope": "Statistics over fresh-process medians/within-process ratios, never pooled replay samples; not independent machine trials",
            "methods": [{"case_index": index, "method": method, "processes": rows,
                         "statistics_ms": process_statistics([r["median_ms"] for r in rows if r["status"] == "measured"])}
                        for (index, method), rows in sorted(grouped.items())],
            "paired_ratios": [{"case_index": index, "comparison": comparison, "processes": rows,
                               "statistics": process_statistics([r["value"] for r in rows])}
                              for (index, comparison), rows in sorted(ratios.items())]}


def _error(error):
    return {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}


def _tensor_hash(tensor):
    # View as bytes rather than numpy's unsupported bfloat16 scalar dtype.
    return hashlib.sha256(tensor.detach().contiguous().view(dtype=__import__("torch").uint8).cpu().numpy().tobytes()).hexdigest()


def _check(actual, expected, dtype):
    import torch
    tolerance = TOLERANCES[dtype]
    torch.testing.assert_close(actual, expected, **tolerance, equal_nan=False)
    diff = (actual.float() - expected.float()).abs()
    return {"passed": True, **tolerance, "max_absolute_error": float(diff.max().item())}


def run_worker(output_dir):
    import torch
    import triton
    from kernel_lab.measurement import capture_callable, sample_captured, summarize_samples
    from tensor_compiler.compiler import compile_program
    from tensor_compiler.workloads import WORKLOADS, benchmark_cases, make_inputs

    output_dir = Path(output_dir).resolve()
    require(output_dir.is_relative_to(ROOT.resolve()) and output_dir.parent.parent == (ROOT / "results" / "compiler_benchmark").resolve()
            and output_dir.is_dir(), "worker output must be its existing registered cohort directory")
    protocol = json.loads((output_dir.parent / "protocol.json").read_text(encoding="utf-8"))
    run = next(r for r in protocol["runs"] if r["name"] == output_dir.name)
    require(protocol["parent_pid"] == os.getppid(), "worker requires its registered live parent")
    require([s["case"] for s in run["cases"]] == benchmark_cases(), "workload suite drift")
    report = {"completed": False, "passed": False, "started_at_utc": utc_now(),
              "process": {"pid": os.getpid(), "parent_pid": os.getppid(), "uuid": uuid.uuid4().hex,
                          "python": sys.executable}, "settings": SETTINGS, "order_seed": run["order_seed"],
              "source_before": {}, "source_after": {}, "cases": [],
              "environment": {"torch": str(torch.__version__), "triton": triton.__version__,
                              "cuda": torch.version.cuda, "cache_paths": {k: os.environ.get(k) for k in
                              ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH")}}}
    report_path = output_dir / "worker.json"
    try:
        report["source_before"] = assert_frozen(protocol["pinned_sha256"])
        require(torch.cuda.is_available(), "CUDA GPU required")
        report["environment"].update({"device_name": torch.cuda.get_device_name(),
            "device_uuid": str(getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "uuid", "unavailable")),
            "compute_capability": list(torch.cuda.get_device_capability())})
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = False
        report["environment"]["numeric_settings"] = {
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "allow_fp16_accumulation": getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", None)}
        with torch.no_grad():
            for spec in run["cases"]:
                assert_frozen(protocol["pinned_sha256"])
                case = spec["case"]
                inputs = make_inputs(case, seed=spec["input_seed"])
                fn = WORKLOADS[case["name"]]
                expected = fn(*inputs)
                torch.cuda.synchronize()
                record = {"spec": spec, "input_sha256": [_tensor_hash(t) for t in inputs],
                          "input_metadata": [{"shape": list(t.shape), "strides": list(t.stride()),
                                              "dtype": str(t.dtype), "device": str(t.device)} for t in inputs],
                          "methods": {name: {"status": "pending", "required": name in REQUIRED,
                              "samples": [], "kernel_count": None, "last_host_dispatch_count": None,
                              "logical_materialized_bytes": None, "materialized_tensor_count": None}
                                      for name in METHODS}}
                report["cases"].append(record)
                captures, callables, programs = {}, {}, {}
                for name in spec["preparation_order"]:
                    row = record["methods"][name]
                    start = time.perf_counter()
                    try:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        if name.startswith("fusion_"):
                            root = output_dir / "compiler_cache" / f"case{spec['index']:02d}" / name
                            program = compile_program(fn, inputs, fusion=name == "fusion_on", cache=True, artifact_root=root)
                            call = lambda p=program, x=inputs: p(*x)
                            programs[name] = program
                        elif name == "inductor":
                            compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False,
                                                     options=dict(INDUCTOR_OPTIONS))
                            call = lambda f=compiled, x=inputs: f(*x)
                        else:
                            call = lambda f=fn, x=inputs: f(*x)
                        actual = call()
                        torch.cuda.synchronize()
                        row["cold_compile_and_first_execution_wall_seconds"] = time.perf_counter() - start
                        row["cold_wall_scope"] = protocol["cold_wall_scope"]
                        row["correctness_before"] = _check(actual, expected, case["dtype"])
                        if name in programs:
                            program = programs[name]
                            row.update({"kernel_count": program.kernel_count,
                                "last_host_dispatch_count": program.last_launch_count,
                                "materialized_tensor_count": program.materialized_tensor_count,
                                "logical_materialized_bytes": program.materialized_bytes,
                                "compilation": program.compilation})
                            row["artifacts"] = program.export_artifacts(output_dir / "artifacts" / f"case{spec['index']:02d}" / name)
                            start = time.perf_counter()
                            reused = compile_program(fn, inputs, fusion=name == "fusion_on", cache=True, artifact_root=root)
                            row["hot_memory_cache_lookup_wall_seconds"] = time.perf_counter() - start
                            require(reused is program, "hot compiler object cache did not reuse the object")
                            row["hot_memory_cache_same_object"] = True
                        callables[name] = call
                        captures[name] = capture_callable(call, calls_per_replay=SETTINGS["calls_per_replay"], warmup=SETTINGS["warmup"])
                        row["status"] = "ready"
                    except Exception as error:
                        if "cold_compile_and_first_execution_wall_seconds" not in row:
                            row["failed_preparation_wall_seconds"] = time.perf_counter() - start
                        row.update({"status": "failed", "error": _error(error)})
                    write_json(report_path, report)
                for round_index, order in enumerate(spec["round_orders"]):
                    for position, name in enumerate(order):
                        row = record["methods"][name]
                        if row["status"] != "ready":
                            continue
                        try:
                            samples = sample_captured(captures[name], samples=SETTINGS["samples"], replay_warmup=SETTINGS["replay_warmup"])
                            row["samples"].extend({**sample, "round": round_index, "sample_index": i,
                                                   "order": position} for i, sample in enumerate(samples))
                        except Exception as error:
                            row.update({"status": "failed", "error": _error(error)})
                    write_json(report_path, report)
                for name, row in record["methods"].items():
                    if row["status"] != "ready":
                        continue
                    try:
                        row["correctness_after"] = _check(captures[name].output, expected, case["dtype"])
                        row["post_uncaptured_correctness"] = _check(callables[name](), expected, case["dtype"])
                        row["summary"] = summarize_samples([sample["per_call_ms"] for sample in row["samples"]])
                        row["status"] = "measured"
                    except Exception as error:
                        row.update({"status": "failed", "error": _error(error)})
                record["input_sha256_after"] = [_tensor_hash(t) for t in inputs]
                require(record["input_sha256_after"] == record["input_sha256"], "benchmark mutated its inputs")
                assert_frozen(protocol["pinned_sha256"])
                write_json(report_path, report)
                del captures, callables, programs
        report["source_after"] = assert_frozen(protocol["pinned_sha256"])
        report["passed"] = all(case["methods"][name]["status"] == "measured" for case in report["cases"] for name in REQUIRED)
        report["completed"] = True
    except Exception as error:
        report["fatal_error"] = _error(error)
        report["source_after"] = source_hashes()
    report["finished_at_utc"] = utc_now()
    write_json(report_path, report)
    return 0 if report["completed"] and report["passed"] else 1


def run_parent(repeats):
    from tensor_compiler.toolchain import ensure_tool
    from tensor_compiler.workloads import benchmark_cases
    require(type(repeats) is int and 2 <= repeats <= 5, "repeats must be an integer in 2..5")
    ensure_tool()  # Build/verify outside all cold compilation and timed intervals.
    cohort_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex
    directory = (ROOT / "results" / "compiler_benchmark" / cohort_id).resolve()
    require(directory.is_relative_to(ROOT.resolve()), "compiler benchmark output resolves outside the project")
    directory.mkdir(parents=True, exist_ok=False)
    pinned = source_hashes()
    protocol = make_protocol(benchmark_cases(), repeats, pinned, cohort_id=cohort_id, parent_pid=os.getpid())
    write_json(directory / "protocol.json", protocol)
    reports, fingerprints = [], None
    passed = True
    for run in protocol["runs"]:
        try:
            assert_frozen(pinned)
        except Exception as error:
            run.update({"status": "not_started_source_drift", "error": str(error)})
            passed = False
            continue
        output = directory / run["name"]
        output.mkdir(exist_ok=False)
        environment = dict(os.environ)
        environment.update({"PYTHONPATH": str(ROOT) + os.pathsep + environment.get("PYTHONPATH", ""),
                            "TRITON_CACHE_DIR": str(output / "triton_cache"),
                            "TORCHINDUCTOR_CACHE_DIR": str(output / "inductor_cache")})
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--output-dir", str(output)]
        run.update({"status": "running", "command": command, "started_at_utc": utc_now()})
        write_json(directory / "execution.json", {"runs": protocol["runs"]})
        try:
            with (output / "stdout.log").open("w", encoding="utf-8") as stdout, (output / "stderr.log").open("w", encoding="utf-8") as stderr:
                child = subprocess.Popen(command, env=environment, stdout=stdout, stderr=stderr)
                run["pid"] = child.pid
                try:
                    run["returncode"] = child.wait(timeout=WORKER_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=30)
                    raise RuntimeError(f"registered worker exceeded {WORKER_TIMEOUT_SECONDS} second safety timeout")
            assert_frozen(pinned)
            report = json.loads((output / "worker.json").read_text(encoding="utf-8"))
            current = validate_worker(report, run, protocol, pid=child.pid)
            require(fingerprints is None or current == fingerprints, "input byte fingerprints differ across fresh processes")
            fingerprints = current
            require(all(r["process"]["uuid"] != report["process"]["uuid"] and r["process"]["pid"] != child.pid for r in reports), "fresh-process identity was reused")
            reports.append(report)
            run["status"] = "passed" if report["passed"] and child.returncode == 0 else "required_method_failed"
            passed &= run["status"] == "passed"
        except Exception as error:
            run.update({"status": "invalid_or_failed", "error": _error(error)})
            passed = False
        run["finished_at_utc"] = utc_now()
        write_json(directory / "execution.json", {"runs": protocol["runs"]})
        write_json(directory / "summary.json", {"passed": passed, **summarize_reports(reports, repeats)})
    write_json(directory / "execution.json", {"completed": True, "passed": passed, "runs": protocol["runs"]})
    write_json(directory / "summary.json", {"passed": passed, **summarize_reports(reports, repeats)})
    print(str(directory))
    return 0 if passed else 1


def main(argv=None):
    # Keep schema1's default/API untouched; schema2 owns its separate protocol,
    # cache namespace, output directory and argument validation.
    route = argparse.ArgumentParser(add_help=False)
    route.add_argument("--suite", choices=("legacy", "dual", "dual-stages"), default="legacy")
    selected, _ = route.parse_known_args(argv)
    if selected.suite != "legacy":
        from tools.dual_backend_benchmark import main as dual_main
        return dual_main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("legacy", "dual", "dual-stages"), default="legacy")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.worker:
        if args.output_dir is None:
            parser.error("--worker requires --output-dir")
        return run_worker(args.output_dir)
    if args.output_dir is not None:
        parser.error("--output-dir is worker-only; parent always creates a unique cohort")
    if not 2 <= args.repeats <= 5:
        parser.error("--repeats must be in 2..5")
    return run_parent(args.repeats)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
