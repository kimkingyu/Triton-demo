"""Budgeted schema-3 stability and GEMM scheduling experiments.

Old measurement suites are unchanged. GPU timing is delegated to the paired
library; this runner prepares all code/data/graphs before sampling, retains
checkpoints, and never promotes an unstable control into a performance claim.
"""

import argparse
import copy
import csv
import datetime as dt
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import compiler_benchmark as legacy
from tools import deepening_protocol as contract

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "deepening_benchmark"
DTYPES = {"fp16": "float16", "bf16": "bfloat16"}


class BudgetExceeded(RuntimeError):
    pass


def _deadline(deadline):
    if time.monotonic() >= deadline:
        raise BudgetExceeded("preregistered monotonic budget exhausted")


def _boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()


def _error(error):
    return {"type": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc()[-12000:]}


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_json(path, value)


def telemetry():
    """Read-only, outside timed windows. N/A is not a measured zero."""
    executable = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    fields = ("name", "uuid", "driver_version", "clocks.current.sm", "clocks.current.memory",
              "temperature.gpu", "power.draw", "pstate", "utilization.gpu")
    command = [executable, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    result = {"observed_at_utc": legacy.utc_now(), "scope": "read-only process-boundary telemetry; not timing or causal attribution",
              "command": command, "available": False, "devices": []}
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
        result.update(returncode=completed.returncode, stdout=completed.stdout[:4000], stderr=completed.stderr[:2000])
        if completed.returncode == 0:
            for values in csv.reader(io.StringIO(completed.stdout)):
                if len(values) == len(fields):
                    result["devices"].append({k: None if v.strip() in ("N/A", "[N/A]", "[Not Supported]") else v.strip()
                                              for k, v in zip(fields, values, strict=True)})
            result["available"] = bool(result["devices"])
    except Exception as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
    return result


def gpu_preflight():
    # Query before importing the CUDA runtime, then retain a real CUDA context
    # in the parent while workers start. Missing hardware is an error, not skip.
    observation = telemetry()
    import torch

    torch.cuda.init()
    anchor = torch.ones(8, device="cuda") + 1
    torch.cuda.synchronize()
    contract.require(anchor.tolist() == [2.0] * 8, "CUDA arithmetic preflight failed")
    return {"python": sys.executable, "torch": str(torch.__version__), "cuda_build": torch.version.cuda,
            "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "probe_passed": True, "telemetry": observation}, anchor


def _precision(torch, protocol):
    requested = protocol["precision"]
    torch.set_float32_matmul_precision(requested["float32_matmul_precision"])
    result = {"float32_matmul_precision": torch.get_float32_matmul_precision()}
    for name, value in requested.items():
        if name == "float32_matmul_precision":
            continue
        if hasattr(torch.backends.cuda.matmul, name):
            setattr(torch.backends.cuda.matmul, name, value)
            result[name] = getattr(torch.backends.cuda.matmul, name)
        else:
            # These experiments require the pinned build, not inferred flags.
            raise RuntimeError(f"required precision option unavailable: {name}")
    contract.require(result == requested, "precision settings differ from protocol")
    return result


def _inputs(case, torch):
    torch.manual_seed(case["input_seed"])
    torch.cuda.manual_seed_all(case["input_seed"])
    dtype = getattr(torch, DTYPES[case["dtype"]])
    if case["op"] == "rmsnorm":
        m, n = case["shape"]
        shapes = ((m, n), (n,))
    elif case["op"] == "gemm":
        m, k, n = case["shape"]
        shapes = ((m, k), (k, n), (n,))
    elif case["op"] == "ffn":
        m, h, intermediate = case["shape"]
        shapes = ((m, h), (h,), (h, intermediate), (h, intermediate), (intermediate, h))
    else:
        raise ValueError("unknown fixed workload")
    return tuple(torch.randn(shape, device="cuda", dtype=dtype) * 0.1 for shape in shapes)


def _workload(case):
    from tensor_compiler.workloads import rms_norm_workload, matmul_relu, ffn

    return {"rmsnorm": rms_norm_workload, "gemm": matmul_relu, "ffn": ffn}[case["op"]]


def _numeric(actual, expected, case, protocol):
    result = legacy._check(actual, expected, DTYPES[case["dtype"]])
    tolerance = protocol["numeric_tolerances"][case["dtype"]]
    contract.require(all(result[k] == tolerance[k] for k in ("atol", "rtol")), "tolerance differs from preregistration")
    return result


def _numeric_ok(method):
    fields = ["numeric_before", "numeric_after", "captured_numeric_before", "captured_numeric_after"]
    spec = method.get("spec", {})
    if spec.get("backend") in contract.BACKENDS and spec.get("config") == "legacy":
        fields += ["independent_numeric_before", "independent_numeric_after"]
    return (method.get("status") in ("ok", "passed", "complete", "ready") and
            all(method.get(k, {}).get("passed") is True for k in fields))


def _safe_name(value):
    return "".join(c if c.isalnum() or c in "_.-" else "_" for c in value)


def _progress(root, run, phase, **values):
    _write(root / f"worker_{run}_progress.json", {"run": run, "phase": phase,
                                                "at_utc": legacy.utc_now(), **values})


def _checkpoint(directory, group):
    # Never rewrite all prior large measurements for each new sample/group.
    _write(directory / "groups" / (_safe_name(group["id"]) + ".json"), group)


class CaptureCalibrationError(RuntimeError):
    def __init__(self, message, partial):
        super().__init__(message)
        self.partial = partial


def _capture_call(call, count):
    from kernel_lab.measurement import capture_callable

    return capture_callable(call, calls_per_replay=count, warmup=5)


def _single_replay_ms(captured, torch):
    device = captured.output.device
    stream = torch.cuda.current_stream(device)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        captured.graph.replay()
        end.record(stream)
        end.synchronize()
        elapsed = float(start.elapsed_time(end))
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"invalid capture calibration interval: {elapsed!r}")
    return elapsed


def capture_for_timing(call, torch, protocol, deadline):
    """Batch fn calls inside one graph to reduce host replay-supply gaps.

    All candidate observations are retained. This is duration calibration, not
    choosing a faster implementation. Formal paired sampling remains separate.
    """
    policy = protocol["capture_policy"]
    target = protocol["settings"]["target_interval_ms"] * policy["target_multiplier"]
    record = {"policy": copy.deepcopy(policy), "target_ms": target, "attempts": [],
              "calls_per_graph": None, "status": "failed", "single_graph_floor_passed": False}
    try:
        for count in policy["choices"]:
            _deadline(deadline)
            captured = _capture_call(call, count)
            observations = []
            attempt = {"calls_per_graph": count, "single_replay_ms": observations}
            record["attempts"].append(attempt)
            for _ in range(policy["pilots_per_choice"]):
                _deadline(deadline)
                observations.append(_single_replay_ms(captured, torch))
            _deadline(deadline)
            met = all(value >= target for value in observations)
            if met or count == policy["choices"][-1]:
                floor = all(value >= policy["min_single_graph_ms"] for value in observations)
                record.update(calls_per_graph=count, status="target_met" if met else "max_calls",
                              single_graph_floor_passed=floor)
                if not floor:
                    raise RuntimeError("maximum capture batch did not reach the single-graph duration floor")
                return captured, record
            del captured
        raise RuntimeError("capture calibration exhausted its fixed choices")
    except Exception as error:
        record["status"] = "failed"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        raise CaptureCalibrationError(str(error), record) from error


def prepare_case(case, root, run, protocol, torch, deadline):
    from tensor_compiler import compile_program

    _deadline(deadline)
    inputs = _inputs(case, torch)
    fn = _workload(case)
    expected = fn(*inputs)
    torch.cuda.synchronize()
    record = {"spec": copy.deepcopy(case), "input_sha256": [legacy._tensor_hash(x) for x in inputs],
              "input_metadata": [{"shape": list(x.shape), "stride": list(x.stride()), "dtype": str(x.dtype),
                                  "device": str(x.device)} for x in inputs],
              "methods": {}, "controls": {}, "comparisons": {}, "numerical_gate_passed": False}
    prepared = {"record": record, "inputs": inputs, "expected": expected,
                "calls": {}, "programs": {}, "captures": {}, "independent": {}}
    directory = root / f"worker_{run}" / case["id"]
    for identifier, spec in case["methods"].items():
        _deadline(deadline)
        method = {"spec": copy.deepcopy(spec), "status": "pending"}
        record["methods"][identifier] = method
        _progress(root, run, "prepare", case=case["id"], method=identifier)
        start = time.perf_counter()
        try:
            if spec["backend"] in contract.BACKENDS:
                program = compile_program(fn, inputs, fusion=True, backend_target=spec["backend"],
                                          backend_options=spec["backend_options"],
                                          artifact_root=directory / "compiler_cache" / _safe_name(identifier))
                prepared["programs"][identifier] = program
                call = lambda p=program, x=inputs: p(*x)
            elif spec["backend"] == "inductor":
                compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False,
                                         options=dict(protocol["inductor_options"]))
                call = lambda f=compiled, x=inputs: f(*x)
            elif spec["backend"] == "eager":
                call = lambda f=fn, x=inputs: f(*x)
            else:
                raise ValueError("unknown method backend")
            actual = call()
            torch.cuda.synchronize()
            method["prepare_and_first_execution_seconds"] = time.perf_counter() - start
            method["prepare_scope"] = "API construction + first execution + sync; shared disk cache allowed; NOT pure cold JIT"
            method["numeric_before"] = _numeric(actual, expected, case, protocol)
            if identifier in prepared["programs"]:
                program = prepared["programs"][identifier]
                method["compilation"] = program.compilation
                method["artifacts"] = program.export_artifacts(directory / "artifacts" / _safe_name(identifier))
            prepared["calls"][identifier] = call
            method["status"] = "ready"
            del actual
        except Exception as error:
            method.update(status="failed", error=_error(error), preparation_failed_seconds=time.perf_counter() - start)
        _write(directory / "preparation.json", record)
    record["numerical_gate_passed"] = all(m.get("numeric_before", {}).get("passed") is True for m in record["methods"].values())
    if record["numerical_gate_passed"]:
        for identifier, call in prepared["calls"].items():
            _deadline(deadline)
            method = record["methods"][identifier]
            _progress(root, run, "capture_calibration", case=case["id"], method=identifier)
            try:
                captured, calibration = capture_for_timing(call, torch, protocol, deadline)
                prepared["captures"][identifier] = captured
                method["capture_batch"] = calibration
                method["captured_numeric_before"] = _numeric(captured.output, expected, case, protocol)
            except CaptureCalibrationError as error:
                method.update(status="failed", capture_batch=error.partial, capture_error=_error(error))
                record["numerical_gate_passed"] = False
            except Exception as error:
                method.update(status="failed", capture_error=_error(error))
                record["numerical_gate_passed"] = False
            _write(directory / "capture_preparation.json", record)
        if record["numerical_gate_passed"]:
            for backend in contract.BACKENDS:
                identifier = backend + ":legacy"
                _deadline(deadline)
                count = prepared["captures"][identifier].calls_per_replay
                prepared["independent"][backend] = _capture_call(prepared["calls"][identifier], count)
                record["methods"][identifier]["independent_numeric_before"] = _numeric(
                    prepared["independent"][backend].output, expected, case, protocol)
    return prepared


def _measure_group(spec, a, b, protocol, orders, deadline):
    from kernel_lab.paired_measurement import measure_pair, summarize_pair, PairedMeasurementError

    result = {"id": spec["id"], "spec": copy.deepcopy(spec), "measurement": None,
              "statistics": None, "execution_passed": False, "status": "failed"}
    try:
        measured = measure_pair(a, b, settings=protocol["settings"], orders=orders, deadline=deadline)
        result.update(measurement=measured, statistics=summarize_pair(measured), execution_passed=True, status="passed")
    except PairedMeasurementError as error:
        result.update(measurement=error.partial, error=_error(error))
    except Exception as error:
        result["error"] = _error(error)
    return result


def measure_case(prepared, root, run, protocol, torch, deadline):
    from kernel_lab.paired_measurement import control_quality

    record = prepared["record"]
    case = record["spec"]
    directory = root / f"worker_{run}" / case["id"]
    orders = protocol["expected_groups"][str(run)]["orders"]
    if not record["numerical_gate_passed"]:
        for kind in ("controls", "comparisons"):
            for identifier, spec in case[kind].items():
                record[kind][identifier] = {"id": identifier, "spec": copy.deepcopy(spec), "measurement": None,
                    "statistics": None, "execution_passed": False, "quality_passed": False,
                    "performance_claim_allowed": False, "status": "failed",
                    "error": {"type": "NumericGateFailed", "message": "case not timed because a required method failed numeric preparation"}}
    else:
        for identifier, spec in case["controls"].items():
            _deadline(deadline)
            _progress(root, run, "control", case=case["id"], group=identifier)
            a = prepared["captures"][spec["method_id"]]
            b = a if spec["kind"] == "same_graph" else prepared["independent"][spec["backend"]]
            group = _measure_group(spec, a, b, protocol, orders[identifier], deadline)
            signature = contract.source_signature(record["methods"][spec["method_id"]]["artifacts"])
            group.update(source_signature_a=signature, source_signature_b=signature,
                         capture_identity={"a": str(id(a.graph)), "b": str(id(b.graph))},
                         program_object_shared=True, performance_claim_allowed=False)
            group["quality"] = (control_quality(group["measurement"], protocol["quality_gate"])
                                if group["execution_passed"] else {"quality_passed": False, "reason": "measurement execution failed"})
            group["status"] = "passed" if group["execution_passed"] and group["quality"]["quality_passed"] else "unstable" if group["execution_passed"] else "failed"
            record["controls"][identifier] = group
            _checkpoint(directory, group)
        for identifier, spec in case["comparisons"].items():
            _deadline(deadline)
            _progress(root, run, "comparison", case=case["id"], group=identifier)
            group = _measure_group(spec, prepared["captures"][spec["a"]], prepared["captures"][spec["b"]],
                                   protocol, orders[identifier], deadline)
            group["control_ids"] = list(spec["control_ids"])
            group["quality_passed"] = all(record["controls"][k].get("quality", {}).get("quality_passed") is True for k in spec["control_ids"])
            # Only after post-measurement numerical checks can a claim be enabled.
            group.update(correctness_passed=False, performance_claim_allowed=False)
            record["comparisons"][identifier] = group
            _checkpoint(directory, group)
    for identifier, call in prepared["calls"].items():
        method = record["methods"][identifier]
        try:
            _deadline(deadline)
            method["numeric_after"] = _numeric(call(), prepared["expected"], case, protocol)
            if identifier in prepared["captures"]:
                method["captured_numeric_after"] = _numeric(prepared["captures"][identifier].output, prepared["expected"], case, protocol)
            method["status"] = "failed" if "capture_error" in method else "ok"
        except Exception as error:
            method.update(status="failed", numeric_after={"passed": False}, error=_error(error))
    for backend, captured in prepared["independent"].items():
        method = record["methods"][backend + ":legacy"]
        try:
            _deadline(deadline)
            method["independent_numeric_after"] = _numeric(captured.output, prepared["expected"], case, protocol)
        except Exception as error:
            method.update(status="failed", independent_numeric_after={"passed": False}, error=_error(error))
    for group in record["comparisons"].values():
        spec = group["spec"]
        correct = all(_numeric_ok(record["methods"].get(spec[label], {})) for label in ("a", "b"))
        executed = group["execution_passed"]
        quality = group.get("quality_passed") is True
        group.update(correctness_passed=correct, performance_claim_allowed=bool(executed and quality and correct),
                     status="passed" if executed and quality and correct else "unstable" if executed and correct else "failed")
        _checkpoint(directory, group)
    record["input_sha256_after"] = [legacy._tensor_hash(x) for x in prepared["inputs"]]
    contract.require(record["input_sha256_after"] == record["input_sha256"], "benchmark mutated input tensors")
    _write(directory / "case.json", record)


def _report_flags(report, protocol):
    expected = {case["id"]: case for case in protocol["cases"]}
    execution = report.get("completed") is True and len(report["cases"]) == len(expected)
    quality = True
    for record in report["cases"]:
        spec = expected[record["spec"]["id"]]
        execution &= set(record["methods"]) == set(spec["methods"]) and all(_numeric_ok(m) for m in record["methods"].values())
        for kind in ("controls", "comparisons"):
            execution &= set(record[kind]) == set(spec[kind]) and all(g.get("execution_passed") is True for g in record[kind].values())
        quality &= set(record["controls"]) == set(spec["controls"]) and all(g.get("quality", {}).get("quality_passed") is True for g in record["controls"].values())
    report["execution_passed"] = bool(execution)
    report["quality_passed"] = bool(execution and quality)


def run_worker(cohort, run, deadline):
    root = Path(cohort).resolve()
    contract.require(root.parent == RESULTS.resolve() and root.is_dir(), "worker requires a registered project-local cohort")
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    contract.validate_protocol(protocol)
    contract.require(run in protocol["runs"] and os.getppid() == protocol["parent"]["pid"], "unregistered run or parent process")
    contract.require(math.isfinite(deadline) and time.monotonic() < deadline <= time.monotonic() + protocol["budgets"]["worker_seconds"] + 10,
                     "invalid worker deadline")
    report = {"schema_version": 3, "cohort_id": protocol["cohort_id"], "run": run,
              "process": {"pid": os.getpid(), "ppid": os.getppid(), "uuid": uuid.uuid4().hex,
                          "python": sys.executable, "boot_id": _boot_id()},
              "started_at_utc": legacy.utc_now(), "completed": False,
              "execution_passed": False, "quality_passed": False, "cases": []}
    output = root / f"worker_{run}.json"
    prepared_cases = []
    try:
        report["source_before"] = contract.source_hashes()
        report["dependencies_before"] = contract.dependency_fingerprint()
        contract.require(report["source_before"] == protocol["pinned"], "source changed before worker")
        contract.require(report["dependencies_before"] == protocol["dependencies"], "dependencies changed before worker")
        report["telemetry_before"] = telemetry()
        import torch

        torch.cuda.init()
        report["precision"] = _precision(torch, protocol)
        report["cache_paths"] = {k: os.environ.get(k) for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TILELANG_CACHE_DIR", "CUDA_CACHE_PATH", "TVM_FFI_CACHE_DIR")}
        cases = {case["id"]: case for case in protocol["cases"]}
        with torch.no_grad():
            # Compile and capture the entire worker's fixed workload set before
            # the first measured pair. No compilation or file scans in windows.
            for identifier in protocol["expected_groups"][str(run)]["case_order"]:
                prepared = prepare_case(cases[identifier], root, run, protocol, torch, deadline)
                prepared_cases.append(prepared)
                report["cases"].append(prepared["record"])
            _write(output, report)
            for prepared in prepared_cases:
                _deadline(deadline)
                measure_case(prepared, root, run, protocol, torch, deadline)
            _deadline(deadline)
            torch.cuda.synchronize()
        report["source_after"] = contract.source_hashes()
        report["dependencies_after"] = contract.dependency_fingerprint()
        report["telemetry_after"] = telemetry()
        contract.require(report["source_after"] == protocol["pinned"], "source changed during worker")
        contract.require(report["dependencies_after"] == protocol["dependencies"], "dependencies changed during worker")
        report["completed"] = True
    except Exception as error:
        report["fatal_error"] = _error(error)
    finally:
        _report_flags(report, protocol)
        report["finished_at_utc"] = legacy.utc_now()
        _write(output, report)
        _progress(root, run, "finished", completed=report["completed"], execution_passed=report["execution_passed"], quality_passed=report["quality_passed"])
    contract.validate_worker(report, run, protocol, pid=os.getpid())
    return 0 if report["execution_passed"] and report["quality_passed"] else 2 if report["execution_passed"] else 1


def _load_reference(path):
    from tools.deepening_audit import audit_cohort

    root = Path(path).resolve()
    if root.name == "summary.json":
        root = root.parent
    contract.require(root.parent == RESULTS.resolve(), "reference must be a project-local deepening cohort")
    audit = audit_cohort(root)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    return {"path": str(summary_path), "sha256": contract.digest(summary_path), "cohort_id": protocol["cohort_id"]}, summary, protocol, audit


def _stop_owned_group(child):
    """Only the session created for this one worker, never arbitrary processes."""
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=5)
    except ProcessLookupError:
        child.wait(timeout=5)


def _summary(reports, protocol):
    try:
        result = contract.summarize_reports(reports, protocol)
    except Exception as error:
        result = {"schema_version": 3, "cohort_id": protocol["cohort_id"], "mode": protocol["mode"],
                  "profile": protocol["profile"], "completed": False, "integrity_passed": False,
                  "execution_passed": False, "quality_passed": False, "performance_claim_allowed": False,
                  "worker_count": len(reports), "error": _error(error)}
    result["reports"] = [f"worker_{report['run']}.json" for report in reports]
    return result


def run_parent(mode, profile=None, gate=None, previous=None):
    contract.require(sys.platform == "linux", "execute with the configured WSL/Linux environment")
    started = time.monotonic()
    total_budget = contract.BUDGETS[mode]["total_seconds"]
    deadline = started + total_budget
    gate_ref = previous_ref = None
    gate_protocol = None
    if mode == "schedule":
        contract.require(gate is not None, "schedule requires --gate from a completed stable cohort")
        gate_ref, gate_summary, gate_protocol, audited = _load_reference(gate)
        contract.require(gate_protocol["mode"] == "stability" and all(audited.get(k) is True for k in ("completed", "integrity_passed", "execution_passed", "quality_passed")),
                         "stability gate has not passed; schedule experiment is not permitted")
        profile = profile or gate_protocol["profile"]
        contract.require(profile == gate_protocol["profile"], "schedule must use its gate's measurement profile")
        if profile == "extended":
            previous_ref = copy.deepcopy(gate_protocol["previous_ref"])
        contract.require(previous is None, "schedule inherits the gate's previous reference")
    else:
        contract.require(gate is None, "stability cannot use --gate")
        profile = profile or "base"
        if profile == "extended":
            contract.require(previous is not None, "extended requires --previous failed base cohort")
            previous_ref, previous_summary, gate_protocol, audited = _load_reference(previous)
            contract.require(gate_protocol["mode"] == "stability" and gate_protocol["profile"] == "base" and
                             audited.get("completed") is True and audited.get("integrity_passed") is True and
                             audited.get("execution_passed") is True and audited.get("quality_passed") is False,
                             "extended is only the preregistered follow-up to a completed, valid but unstable base")
        else:
            contract.require(previous is None, "base may not select an earlier favorable result")
    preflight, cuda_anchor = gpu_preflight()
    from tensor_compiler.toolchain import ensure_tool

    ensure_tool()
    _deadline(deadline)
    pinned, dependencies = contract.source_hashes(), contract.dependency_fingerprint()
    contract.validate_dependencies(dependencies, require_installed=True)
    if gate_protocol is not None:
        contract.require(gate_protocol["pinned"] == pinned and gate_protocol["dependencies"] == dependencies,
                         "gate source/dependency fingerprint differs; do not reuse a stale gate")
    label = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex[:16]
    root = (RESULTS / label).resolve()
    root.mkdir(parents=True, exist_ok=False)
    parent = {"pid": os.getpid(), "uuid": uuid.uuid4().hex, "python": sys.executable, "boot_id": _boot_id()}
    protocol = contract.make_protocol(mode, profile, pinned, dependencies, cohort_id=label, parent=parent,
                                      gate_ref=gate_ref, previous_ref=previous_ref)
    contract.snapshot_sources(root / "source_snapshot", pinned)
    _write(root / "dependency_snapshot.json", dependencies)
    _write(root / "protocol.json", protocol)
    _write(root / "preflight.json", preflight)
    print("COHORT", root, flush=True)
    execution = {"schema_version": 3, "cohort_id": label, "parent": parent, "completed": False,
                 "started_at_utc": legacy.utc_now(), "total_budget_seconds": total_budget, "runs": []}
    reports = []
    _write(root / "summary.json", _summary(reports, protocol))
    _write(root / "execution.json", execution)
    cache_key = contract.canonical_hash({"pinned": pinned, "dependencies": dependencies})
    cache_root = ROOT / ".cache" / "deepening" / cache_key
    try:
        for run in protocol["runs"]:
            _deadline(deadline)
            contract.require(contract.source_hashes() == pinned, "source drift before worker")
            budget = min(protocol["budgets"]["worker_seconds"], deadline - time.monotonic())
            worker_deadline = time.monotonic() + budget
            folder = root / f"worker_{run}"
            folder.mkdir(exist_ok=False)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            for key, name in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                              ("TILELANG_CACHE_DIR", "tilelang"), ("CUDA_CACHE_PATH", "cuda"), ("TVM_FFI_CACHE_DIR", "tvm_ffi")):
                (cache_root / name).mkdir(parents=True, exist_ok=True)
                env[key] = str(cache_root / name)
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--cohort", str(root),
                       "--run", str(run), "--deadline", repr(worker_deadline), "--mode", mode, "--profile", profile]
            entry = {"run": run, "status": "running", "budget_seconds": budget, "command": command,
                     "started_at_utc": legacy.utc_now()}
            execution["runs"].append(entry)
            with (folder / "stdout.log").open("x", encoding="utf-8") as stdout, (folder / "stderr.log").open("x", encoding="utf-8") as stderr:
                child = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, start_new_session=True)
                entry["pid"] = child.pid
                _write(root / "execution.json", execution)
                try:
                    entry["returncode"] = child.wait(timeout=max(0.01, worker_deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    _stop_owned_group(child)
                    entry.update(status="timeout", returncode=child.returncode)
            entry["finished_at_utc"] = legacy.utc_now()
            report_path = root / f"worker_{run}.json"
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                state = contract.validate_worker(report, run, protocol, pid=child.pid)
                reports.append(report)
                if entry["status"] != "timeout":
                    entry["status"] = "passed" if state["execution_passed"] and state["quality_passed"] else "unstable" if state["execution_passed"] else "failed"
            else:
                entry["status"] = "missing_report" if entry["status"] != "timeout" else "timeout"
            _write(root / "execution.json", execution)
            _write(root / "summary.json", _summary(reports, protocol))
            print("RUN", run, entry["status"], flush=True)
            if entry["returncode"] not in (0, 2) or entry["status"] in ("failed", "timeout", "missing_report"):
                break
    except Exception as error:
        execution["fatal_error"] = _error(error)
    finally:
        execution["completed"] = True
        execution["finished_at_utc"] = legacy.utc_now()
        execution["wall_seconds"] = time.monotonic() - started
        summary = _summary(reports, protocol)
        _write(root / "execution.json", execution)
        _write(root / "summary.json", summary)
        print(json.dumps({"cohort": str(root), "completed": summary["completed"], "integrity_passed": summary["integrity_passed"],
                          "execution_passed": summary["execution_passed"], "quality_passed": summary["quality_passed"]}), flush=True)
    del cuda_anchor
    return 0 if summary["execution_passed"] and summary["quality_passed"] else 2 if summary["execution_passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stability", "schedule"), default="stability")
    parser.add_argument("--profile", choices=("base", "extended"))
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cohort", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps({"mode": args.mode, "budgets": contract.BUDGETS[args.mode],
                          "cases": contract.fixed_cases(args.mode), "scope": "description only; no GPU experiment executed"}, indent=2))
        return 0
    if args.worker:
        if args.cohort is None or args.run is None or args.deadline is None:
            parser.error("worker requires its registered cohort, run and deadline")
        protocol = json.loads((args.cohort / "protocol.json").read_text(encoding="utf-8"))
        if args.mode != protocol["mode"] or args.profile != protocol["profile"]:
            parser.error("worker mode/profile differs from its protocol")
        return run_worker(args.cohort, args.run, args.deadline)
    if any(value is not None for value in (args.cohort, args.run, args.deadline)):
        parser.error("worker-only arguments cannot be used by a parent")
    return run_parent(args.mode, args.profile, args.gate, args.previous)


if __name__ == "__main__":
    raise SystemExit(main())
