"""Schema 3 experiment contracts. Standard library only; importing never starts CUDA.

The dependency inventory hashes lock files, distribution METADATA/RECORD bytes,
and explicitly selected compiler binaries. It is NOT a full installed-file audit,
a reinstall verification, an independent GPU replication, or a signature.
"""

import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 3
BACKENDS = ("triton", "tilelang")
PROFILES = ("base", "extended")
QUALITY_GATE = {"median_low": 0.95, "median_high": 1.05, "block_low": 0.90,
                "block_high": 1.10, "min_fraction": 0.90}
NUMERIC_TOLERANCES = {"fp16": {"rtol": 0.002, "atol": 0.002}, "bf16": {"rtol": 0.02, "atol": 0.02}}
PRECISION = {"float32_matmul_precision": "highest", "allow_tf32": False,
             "allow_fp16_reduced_precision_reduction": False,
             "allow_bf16_reduced_precision_reduction": False, "allow_fp16_accumulation": False}
INDUCTOR_OPTIONS = {"max_autotune": False, "max_autotune_gemm": False, "triton.cudagraphs": False}
CAPTURE_POLICY = {"choices": [16, 64, 256, 1024, 4096], "pilots_per_choice": 2,
                  "target_multiplier": 2.0, "min_single_graph_ms": 0.5}
BUDGETS = {"stability": {"total_seconds": 900, "worker_seconds": 300},
           "schedule": {"total_seconds": 2700, "worker_seconds": 1200}}
REQUIRED_SOURCES = ("tools/deepening_protocol.py", "tools/deepening_benchmark.py",
                    "tools/deepening_audit.py", "kernel_lab/paired_measurement.py",
                    "kernel_lab/measurement.py", "tools/compiler_benchmark.py", "requirements.lock.txt",
                    "requirements.tilelang.lock.txt", "third_party_sources.json",
                    ".build/tensor_compiler/tcg-opt")
DEPENDENCIES = ("torch", "triton", "tilelang", "tvm-ffi", "apache-tvm-ffi",
                "torch-c-dlpack-ext", "numpy", "liger-kernel", "cuda-bindings",
                "cuda-pathfinder", "cuda-toolkit", "nvidia-cublas", "nvidia-cuda-cccl",
                "nvidia-cuda-crt", "nvidia-cuda-cupti", "nvidia-cuda-nvcc",
                "nvidia-cuda-nvrtc", "nvidia-cuda-runtime", "nvidia-cudnn-cu13",
                "nvidia-cufft", "nvidia-curand", "nvidia-cusolver", "nvidia-cusparse",
                "nvidia-cusparselt-cu13", "nvidia-nccl-cu13", "nvidia-nvjitlink",
                "nvidia-nvshmem-cu13", "nvidia-nvtx", "nvidia-nvvm")
FINGERPRINT_SCOPE = ("lock SHA256; installed distribution versions and actual METADATA/RECORD "
                     "bytes; explicitly enumerated compiler binaries; not all site-packages "
                     "file contents and not a reinstall verification")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_info(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def source_hashes(root=ROOT):
    root = Path(root).resolve()
    paths = {root / name for name in REQUIRED_SOURCES}
    for directory in ("tensor_compiler", "kernel_lab", "compiler"):
        paths.update(p for p in (root / directory).rglob("*") if p.is_file()
                     and p.suffix in (".py", ".cpp", ".h", ".td", ".txt", ".cmake"))
    for name in ("CMakeLists.txt", "pyproject.toml", "tools/compiler_benchmark.py",
                 "tools/compiler_audit.py", "tools/dual_backend_benchmark.py",
                 "tools/dual_backend_audit.py"):
        if (root / name).is_file():
            paths.add(root / name)
    missing = [str(p.relative_to(root)) for p in paths if not p.is_file()]
    require(not missing, "required frozen source missing: " + ", ".join(missing))
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(paths)}


def snapshot_sources(path, pinned, root=ROOT):
    root, target = Path(root).resolve(), Path(path).resolve()
    target.mkdir(parents=True, exist_ok=True)
    require(not any(target.iterdir()), "source snapshot must initially be empty")
    for name, expected in pinned.items():
        source = (root / name).resolve()
        require(source.is_relative_to(root) and source.is_file() and digest(source) == expected,
                "source drift or unsafe snapshot path: " + name)
        destination = (target / name).resolve()
        require(destination.is_relative_to(target), "snapshot path escapes directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        require(digest(destination) == expected, "snapshot copy mismatch")
    return dict(pinned)


def _distribution(name):
    try:
        dist = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return {"available": False, "reason": "distribution unavailable"}, []
    metadata, binary_paths = {}, []
    for entry in dist.files or ():
        path = Path(dist.locate_file(entry))
        if entry.name in ("METADATA", "RECORD") and ".dist-info" in str(entry):
            metadata[entry.name] = file_info(path) if path.is_file() else {"available": False}
        lower = entry.name.lower()
        if (lower in ("nvcc", "nvcc.exe", "ptxas", "ptxas.exe", "cicc", "cicc.exe")
                or ("libdevice" in lower and lower.endswith(".bc"))
                or (any(part in lower for part in ("libtriton", "libtilelang", "libtvm_ffi", "tvm_ffi", "libtvm"))
                    and (lower.endswith((".so", ".dll", ".dylib", ".pyd")) or ".so." in lower))):
            if path.is_file():
                binary_paths.append(path.resolve())
    for key in ("METADATA", "RECORD"):
        metadata.setdefault(key, {"available": False, "reason": "file not listed by distribution"})
    return {"available": True, "version": dist.version, "metadata": metadata}, binary_paths


def dependency_fingerprint(root=None):
    root = Path(root or ROOT).resolve()
    packages, binaries = {}, set()
    # Enumerate distribution metadata, never walk installed package contents.
    # Explicit required/optional seeds survive even when not installed.
    names = set(DEPENDENCIES)
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            names.add(re.sub(r"[-_.]+", "-", name).lower())
    for name in sorted(names):
        packages[name], located = _distribution(name)
        binaries.update(located)
    for command in ("nvcc", "ptxas", "cicc"):
        located = shutil.which(command)
        if located:
            binaries.add(Path(located).resolve())
    for key in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(key):
            cuda = Path(os.environ[key])
            for pattern in ("bin/nvcc*", "bin/ptxas*", "nvvm/bin/cicc*", "nvvm/libdevice/libdevice*.bc"):
                binaries.update(p.resolve() for p in cuda.glob(pattern) if p.is_file())
    optimizer = root / ".build/tensor_compiler/tcg-opt"
    if optimizer.is_file():
        binaries.add(optimizer.resolve())
    locks = {name: file_info(root / name) if (root / name).is_file()
             else {"available": False, "reason": "lock unavailable"}
             for name in ("requirements.lock.txt", "requirements.tilelang.lock.txt")}
    inventory = {str(path): file_info(path) for path in sorted(binaries)}
    categories = {}
    for label, predicate in {
        "optimizer": lambda p: p.name in ("tcg-opt", "tcg-opt.exe"),
        "nvcc": lambda p: p.name in ("nvcc", "nvcc.exe"),
        "ptxas": lambda p: p.name in ("ptxas", "ptxas.exe"),
        "cicc": lambda p: p.name in ("cicc", "cicc.exe"),
        "libdevice": lambda p: "libdevice" in p.name and p.suffix == ".bc",
        "libtriton": lambda p: "libtriton" in p.name.lower(),
        "libtilelang": lambda p: "libtilelang" in p.name.lower(),
        "tvmffi": lambda p: "tvm" in p.name.lower(),
    }.items():
        found = [str(p) for p in sorted(binaries) if predicate(p)]
        categories[label] = {"available": bool(found), "paths": found,
                             **({} if found else {"reason": "not locatable in selected compiler paths"})}
    return {"schema_version": 1, "scope": FINGERPRINT_SCOPE,
            "python": {"version": sys.version, **file_info(sys.executable)},
            "locks": locks, "packages": packages, "binaries": inventory,
            "compiler_categories": categories}


def validate_dependencies(value, *, require_installed=False):
    require(value.get("schema_version") == 1 and value.get("scope") == FINGERPRINT_SCOPE,
            "dependency fingerprint scope mismatch")
    require(valid_hash(value.get("python", {}).get("sha256")), "missing Python fingerprint")
    require(set(DEPENDENCIES).issubset(value.get("packages", {})), "dependency inventory incomplete")
    for name, package in value["packages"].items():
        require(type(package.get("available")) is bool, "dependency availability missing")
        if package["available"]:
            require(bool(package.get("version")), "dependency version missing")
            require(set(package.get("metadata", {})) == {"METADATA", "RECORD"}, "dependency metadata missing")
            for info in package["metadata"].values():
                require(valid_hash(info.get("sha256")) or info.get("available") is False,
                        "invalid distribution metadata fingerprint")
    for name in ("requirements.lock.txt", "requirements.tilelang.lock.txt"):
        require(valid_hash(value.get("locks", {}).get(name, {}).get("sha256")), "missing lock fingerprint")
    for info in value.get("binaries", {}).values():
        require(valid_hash(info.get("sha256")) and type(info.get("bytes")) is int and info["bytes"] > 0,
                "invalid compiler binary fingerprint")
    require(set(value.get("compiler_categories", {})) == {"optimizer", "nvcc", "ptxas", "cicc", "libdevice", "libtriton", "libtilelang", "tvmffi"},
            "compiler availability inventory missing")
    for category in value["compiler_categories"].values():
        paths = category.get("paths")
        require(type(category.get("available")) is bool and isinstance(paths, list)
                and category["available"] == bool(paths) and len(set(paths)) == len(paths)
                and all(path in value["binaries"] for path in paths), "compiler category availability/path mismatch")
    if require_installed:
        require(all(value["packages"][n]["available"] for n in ("torch", "triton", "tilelang")),
                "required backend distribution unavailable")
        require(any(value["packages"][n]["available"] for n in ("tvm-ffi", "apache-tvm-ffi")), "required TVM FFI unavailable")
        require(value["compiler_categories"]["optimizer"]["available"], "optimizer unavailable")
    return True


def _method(backend, config="legacy"):
    identifier = backend if backend in ("eager", "inductor") else backend + ":" + config
    options = {"num_stages": 2}
    if config != "legacy":
        options["gemm_config"] = config
    return {"id": identifier, "backend": backend, "config": config, "fusion": True,
            "backend_options": options}


def fixed_cases(mode):
    require(mode in BUDGETS, "unknown deepening mode")
    definitions = [("rmsnorm", shape, "stability") for shape in ((32, 1024), (37, 257))] if mode == "stability" else [
        ("gemm", (128, 512, 512), "development"), ("gemm", (64, 1024, 2048), "development"),
        ("gemm", (96, 768, 1536), "heldout"), ("gemm", (37, 257, 193), "heldout"),
        ("ffn", (128, 2048, 8192), "integration")]
    result = []
    for op, shape, split in definitions:
        for dtype in ("fp16", "bf16"):
            identifier = "_".join((op, *(str(v) for v in shape), dtype))
            case = {"id": identifier, "op": op, "shape": list(shape), "dtype": dtype,
                    "split": split, "input_seed": 172900 + len(result),
                    "methods": {}, "controls": {}, "comparisons": {}}
            configs = ("legacy",) if mode == "stability" else (("legacy", "shape") if op == "ffn" else ("legacy", "balanced", "wide", "deep", "shape"))
            for backend in BACKENDS:
                for config in configs:
                    method = _method(backend, config)
                    case["methods"][method["id"]] = method
                control_ids = []
                for kind in ("same_graph", "separate_graph"):
                    group = identifier + ":" + backend + ":aa:" + kind
                    case["controls"][group] = {"id": group, "backend": backend, "kind": kind,
                                                "method_id": backend + ":legacy"}
                    control_ids.append(group)
                if mode == "schedule":
                    for candidate in configs[1:]:
                        group = identifier + ":" + backend + ":legacy_vs_" + candidate
                        case["comparisons"][group] = {"id": group, "backend": backend,
                            "a": backend + ":legacy", "b": backend + ":" + candidate,
                            "control_ids": list(control_ids)}
                    if op == "ffn":
                        for external in ("eager", "inductor"):
                            case["methods"][external] = _method(external)
                            group = identifier + ":" + backend + ":" + external + "_vs_shape"
                            case["comparisons"][group] = {"id": group, "backend": backend,
                                "a": external, "b": backend + ":shape", "control_ids": list(control_ids)}
            result.append(case)
    return result


_PAIRED = None


def paired_module():
    """Load the stdlib-only file without the GPU-importing kernel_lab package."""
    global _PAIRED
    if _PAIRED is None:
        spec = importlib.util.spec_from_file_location("_deepening_paired_cpu", ROOT / "kernel_lab/paired_measurement.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PAIRED = module
    return _PAIRED


def _settings(profile):
    paired = paired_module()
    return copy.deepcopy(paired.DEFAULT_SETTINGS if profile == "base" else paired.EXTENDED_SETTINGS)


def _groups(cases, cohort_id):
    make_orders = paired_module().make_orders
    result = {}
    # Cohort-independent schedule: changing a label cannot select a nicer order.
    for run in (1, 2, 3):
        order = [case["id"] for case in cases]
        random.Random(33000 + run).shuffle(order)
        groups = {}
        for index, case in enumerate(cases):
            for number, group in enumerate([*case["controls"], *case["comparisons"]]):
                groups[group] = make_orders(91000 + run * 10000 + index * 100 + number, blocks=10)
        result[str(run)] = {"case_order": order, "orders": groups}
    return result


def _reference(reference):
    return isinstance(reference, dict) and bool(reference.get("path")) and valid_hash(reference.get("sha256")) and bool(reference.get("cohort_id"))


def make_protocol(mode, profile, pinned, dependencies, *, cohort_id, parent, gate_ref=None, previous_ref=None):
    require(mode in BUDGETS and profile in PROFILES, "unknown mode/profile")
    cases = fixed_cases(mode)
    value = {"schema_version": SCHEMA_VERSION, "cohort_id": cohort_id, "mode": mode,
             "profile": profile, "pinned": copy.deepcopy(pinned), "dependencies": copy.deepcopy(dependencies),
             "parent": copy.deepcopy(parent), "runs": [1, 2, 3], "cases": cases,
             "expected_groups": _groups(cases, cohort_id), "settings": _settings(profile),
             "quality_gate": dict(QUALITY_GATE), "budgets": dict(BUDGETS[mode]),
             "numeric_tolerances": copy.deepcopy(NUMERIC_TOLERANCES), "precision": dict(PRECISION),
             "inductor_options": dict(INDUCTOR_OPTIONS), "capture_policy": copy.deepcopy(CAPTURE_POLICY),
             "gate_ref": copy.deepcopy(gate_ref), "previous_ref": copy.deepcopy(previous_ref),
             "execution_policy": {"serial_fresh_processes": 3, "warm_disk_cache_allowed": True,
                 "cold_jit_claim_allowed": False, "input_seed_fixed_across_runs": True,
                 "gemm_policy_version": "shape-v1", "num_stages": 2, "fusion": True},
             "assurance_boundary": FINGERPRINT_SCOPE,
             "audit_claim": "offline consistency only; not GPU replication or statistical significance"}
    validate_protocol(value)
    return value


def validate_protocol(value):
    require(value.get("schema_version") == SCHEMA_VERSION, "wrong schema version")
    mode, profile = value.get("mode"), value.get("profile")
    require(mode in BUDGETS and profile in PROFILES and bool(value.get("cohort_id")), "invalid mode/profile/cohort")
    require(value.get("runs") == [1, 2, 3] and value.get("budgets") == BUDGETS[mode], "process count/budget drift")
    require(value.get("quality_gate") == QUALITY_GATE and value.get("settings") == _settings(profile), "measurement settings/gate drift")
    require(value.get("capture_policy") == CAPTURE_POLICY, "capture length policy drift")
    require(value.get("numeric_tolerances") == NUMERIC_TOLERANCES and value.get("precision") == PRECISION
            and value.get("inductor_options") == INDUCTOR_OPTIONS, "numerical/precision/inductor policy drift")
    require(value.get("cases") == fixed_cases(mode), "case/method/backend/input seed drift")
    require(value.get("expected_groups") == _groups(value["cases"], value["cohort_id"]), "sampling/case orders drift")
    require(value.get("assurance_boundary") == FINGERPRINT_SCOPE, "assurance boundary changed")
    require(value.get("execution_policy") == {"serial_fresh_processes": 3, "warm_disk_cache_allowed": True,
        "cold_jit_claim_allowed": False, "input_seed_fixed_across_runs": True,
        "gemm_policy_version": "shape-v1", "num_stages": 2, "fusion": True}, "execution policy drift")
    parent = value.get("parent", {})
    require(type(parent.get("pid")) is int and parent["pid"] > 0 and all(parent.get(k) for k in ("uuid", "python", "boot_id")), "parent identity incomplete")
    pinned = value.get("pinned", {})
    require(set(REQUIRED_SOURCES).issubset(pinned) and all(valid_hash(v) for v in pinned.values()), "frozen source inventory incomplete")
    for name in pinned:
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and "\\" not in name, "unsafe pinned path")
    validate_dependencies(value.get("dependencies", {}))
    if mode == "schedule":
        require(_reference(value.get("gate_ref")), "schedule needs stability gate reference")
    else:
        require(value.get("gate_ref") is None, "stability may not have a gate reference")
    if profile == "extended":
        require(_reference(value.get("previous_ref")), "extended requires failed base reference")
    else:
        require(value.get("previous_ref") is None, "base may not select a previous result")
    return True


def _finite(value, positive=False):
    return type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0)


def validate_capture_batch(batch, protocol, *, complete=True):
    """Recompute first acceptable Graph length; no timing-based sample selection."""
    require(isinstance(batch, dict) and batch.get("policy") == protocol["capture_policy"], "capture batch policy mismatch")
    policy = protocol["capture_policy"]
    target = protocol["settings"]["target_interval_ms"] * policy["target_multiplier"]
    require(batch.get("target_ms") == target, "capture target drift")
    attempts = batch.get("attempts")
    require(isinstance(attempts, list) and len(attempts) <= len(policy["choices"]), "capture attempt count exceeds policy")
    if complete:
        require(bool(attempts), "successful capture has no pilots")
    target_met = False
    for index, attempt in enumerate(attempts):
        require(isinstance(attempt, dict) and type(attempt.get("calls_per_graph")) is int
                and attempt["calls_per_graph"] == policy["choices"][index], "capture choices skipped/reordered/out of range")
        pilots = attempt.get("single_replay_ms")
        require(isinstance(pilots, list) and len(pilots) <= policy["pilots_per_choice"]
                and all(_finite(value, positive=True) for value in pilots), "capture pilot time/count invalid")
        require(len(pilots) == policy["pilots_per_choice"] or (not complete and index == len(attempts) - 1), "incomplete capture pilots")
        require(not target_met, "capture continued after first accepted length")
        target_met = len(pilots) == policy["pilots_per_choice"] and all(value >= target for value in pilots)
    if complete:
        selected = attempts[-1]["calls_per_graph"]
        floor = all(value >= policy["min_single_graph_ms"] for value in attempts[-1]["single_replay_ms"])
        require(target_met or selected == policy["choices"][-1], "capture stopped before target or maximum length")
        require(batch.get("calls_per_graph") == selected and type(batch.get("calls_per_graph")) is int,
                "selected Graph length differs from pilot sequence")
        require(batch.get("status") == ("target_met" if target_met else "max_calls"), "capture selection status mismatch")
        require(floor and batch.get("single_graph_floor_passed") is True, "single Graph duration floor failed")
    else:
        if batch.get("single_graph_floor_passed") is True:
            require(bool(attempts) and len(attempts[-1]["single_replay_ms"]) == policy["pilots_per_choice"]
                    and all(value >= policy["min_single_graph_ms"] for value in attempts[-1]["single_replay_ms"]), "partial capture invents floor pass")
    return True


def _numeric(row, dtype):
    if not isinstance(row, dict) or row.get("passed") is not True:
        return False
    require(all(row.get(k) == v for k, v in NUMERIC_TOLERANCES[dtype].items()), "numerical tolerance drift")
    require(_finite(row.get("max_absolute_error")), "numerical error must be finite and nonnegative")
    return True


def _hash_tree(value):
    if isinstance(value, str):
        return valid_hash(value)
    if isinstance(value, list):
        return bool(value) and all(_hash_tree(v) for v in value)
    if isinstance(value, dict):
        return bool(value) and all(_hash_tree(v) for v in value.values())
    return False


def source_signature(artifacts):
    units = artifacts.get("units", [])
    require(bool(units), "cannot fingerprint empty executable units")
    return canonical_hash([{ "id": unit["id"], "backend_target": unit["backend_target"],
        "source_sha256": unit["files"]["source"]["sha256"], "grid": unit["grid"],
        "options": unit["options"]} for unit in units])


def validate_gemm_plan(compilation, spec, case):
    plan = compilation.get("gemm_plan")
    require(isinstance(plan, dict) and plan.get("policy_version") == "shape-v1" and isinstance(plan.get("decisions"), list), "missing GEMM plan")
    decisions = plan["decisions"]
    if case["op"] == "rmsnorm":
        require(not decisions, "RMSNorm contains unexpected GEMM decisions")
        return True
    shape = case["shape"]
    expected = [(shape[0], shape[2], shape[1])] if case["op"] == "gemm" else [(shape[0], shape[2], shape[1]), (shape[0], shape[2], shape[1]), (shape[0], shape[1], shape[2])]
    require([(d.get("M"), d.get("N"), d.get("K")) for d in decisions] == expected, "GEMM plan dimensions differ from workload")
    require(len({d.get("node_id") for d in decisions}) == len(decisions), "duplicate GEMM node decision")
    for decision in decisions:
        m, n, k = decision["M"], decision["N"], decision["K"]
        requested = spec["config"]
        effective = requested
        if requested == "shape":
            effective = "legacy" if m < 64 or n < 64 or k < 32 or k % 32 or n % 32 else ("wide" if n >= 256 and k >= 256 else "balanced")
        tile = {"legacy": (32, 32, 32), "balanced": (64, 64, 32), "wide": (64, 128, 32), "deep": (64, 64, 64)}[effective]
        require(decision.get("requested_preset") == requested and decision.get("effective_preset") == effective and tuple(decision.get(k) for k in ("BM", "BN", "BK")) == tile,
                "GEMM tile/config decision mismatch")
        require(decision.get("num_stages") == 2 and decision.get("num_warps") == 4 and decision.get("threads") == 128
                and decision.get("policy_version") == "shape-v1" and bool(decision.get("reason")) and bool(decision.get("unit_id")), "GEMM launch/policy facts missing")
    return True


def validate_worker(report, run, protocol, pid=None):
    """Validate all available records; incomplete failures remain failures, not erased.

    Return computed states. Invalid integrity raises ValueError. An incomplete
    execution with truthful flags can still have a valid integrity record.
    """
    paired = paired_module()
    validate_measurement, summarize_pair, control_quality = paired.validate_measurement, paired.summarize_pair, paired.control_quality
    validate_protocol(protocol)
    require(run in protocol["runs"] and report.get("schema_version") == 3 and report.get("run") == run
            and report.get("cohort_id") == protocol["cohort_id"], "worker cohort/run mismatch")
    process = report.get("process", {})
    require(type(process.get("pid")) is int and process["pid"] > 0 and process["pid"] != protocol["parent"]["pid"], "invalid worker PID")
    require(pid is None or process["pid"] == pid, "spawned worker PID mismatch")
    require(process.get("ppid") == protocol["parent"]["pid"] and process.get("python") == protocol["parent"]["python"]
            and process.get("boot_id") == protocol["parent"]["boot_id"] and bool(process.get("uuid")), "worker parent/python/boot identity mismatch")
    for key in ("source_before", "source_after"):
        if key in report:
            require(report[key] == protocol["pinned"], "worker source drift")
    for key in ("dependencies_before", "dependencies_after"):
        if key in report:
            require(report[key] == protocol["dependencies"], "worker dependency drift")
    completed = report.get("completed") is True
    if "precision" in report or completed:
        require(report.get("precision") == protocol["precision"], "worker actual precision drift")
    if completed:
        require(all(k in report for k in ("source_before", "source_after", "dependencies_before", "dependencies_after", "telemetry_before", "telemetry_after")), "completed worker missing before/after observations")
    expected_cases = {case["id"]: case for case in protocol["cases"]}
    records = report.get("cases", [])
    require(isinstance(records, list), "worker cases must be a list")
    observed_order = [row.get("spec", {}).get("id") for row in records]
    expected_order = protocol["expected_groups"][str(run)]["case_order"]
    require(observed_order == expected_order[:len(observed_order)], "case order/duplicate/unknown case mismatch")
    all_executed, all_quality = completed and len(records) == len(expected_cases), True
    for record in records:
        case = expected_cases[record["spec"]["id"]]
        require(record["spec"] == case, "case specification drift")
        hashes = record.get("input_sha256")
        if hashes is not None:
            require(_hash_tree(hashes), "invalid input hash")
        if "input_sha256_after" in record:
            require(record["input_sha256_after"] == hashes, "input changed during measurement")
        if completed:
            require(hashes is not None and record.get("input_sha256_after") == hashes and bool(record.get("input_metadata")), "input before/after/metadata missing")
        methods = record.get("methods", {})
        require(set(methods).issubset(case["methods"]), "unknown/cross-backend method")
        case_execution = set(methods) == set(case["methods"])
        method_correctness = {}
        for identifier, method in methods.items():
            spec = case["methods"][identifier]
            require(method.get("spec") == spec, "method backend/config spec mismatch")
            before_ok, after_ok = _numeric(method.get("numeric_before"), case["dtype"]), _numeric(method.get("numeric_after"), case["dtype"])
            capture_ok = all(_numeric(method.get(k), case["dtype"]) for k in ("captured_numeric_before", "captured_numeric_after"))
            independent_ok = all(_numeric(method.get(k), case["dtype"]) for k in ("independent_numeric_before", "independent_numeric_after")) if spec["backend"] in BACKENDS and spec["config"] == "legacy" else True
            executed = method.get("status") in ("ok", "passed", "complete", "ready") and before_ok and after_ok and capture_ok and independent_ok
            if executed or method.get("capture_batch") is not None:
                validate_capture_batch(method.get("capture_batch"), protocol, complete=executed)
            method_correctness[identifier] = executed
            case_execution &= executed
            if executed:
                require(_finite(method.get("prepare_and_first_execution_seconds")), "missing preparation time")
                if spec["backend"] in BACKENDS:
                    compilation = method.get("compilation", {})
                    identity = compilation.get("identity", {})
                    require(identity.get("backend_target") == spec["backend"] and identity.get("backend_options") == spec["backend_options"]
                            and identity.get("fusion") is True and identity.get("gemm_policy_version") == "shape-v1", "compiled identity backend/options mismatch")
                    require(canonical_hash(identity) == compilation.get("cache_key"), "compiled cache identity hash mismatch")
                    require(bool(method.get("artifacts")), "compiled method missing artifacts")
                    validate_gemm_plan(compilation, spec, case)
        control_quality_flags = {}
        for kind in ("controls", "comparisons"):
            groups = record.get(kind, {})
            require(set(groups).issubset(case[kind]), "unknown or cross-backend group")
            case_execution &= set(groups) == set(case[kind])
            for identifier, group in groups.items():
                spec = case[kind][identifier]
                require(group.get("id") == identifier and group.get("spec") == spec, "group identity/spec mismatch")
                measurement = group.get("measurement")
                if measurement is None:
                    require(group.get("execution_passed") is False, "missing measurement marked passed")
                    case_execution = False
                    if kind == "controls":
                        control_quality_flags[identifier] = False
                    continue
                require(measurement.get("settings") == protocol["settings"] and measurement.get("orders") == protocol["expected_groups"][str(run)]["orders"][identifier], "measurement settings/frozen order drift")
                referenced = {"A": spec["method_id"], "B": spec["method_id"]} if kind == "controls" else {"A": spec["a"], "B": spec["b"]}
                for label, capture in measurement.get("captures", {}).items():
                    require(label in referenced, "unknown measurement capture label")
                    batch = methods.get(referenced[label], {}).get("capture_batch")
                    validate_capture_batch(batch, protocol)
                    require(capture.get("calls_per_replay") == batch["calls_per_graph"], "measurement replay denominator differs from selected Graph length")
                if measurement.get("execution_valid") is not True:
                    require(group.get("execution_passed") is False and bool(group.get("error") or measurement.get("failure")), "partial measurement missing failure record")
                    require(group.get("statistics") is None and group.get("performance_claim_allowed", False) is False,
                            "partial measurement claims statistics/performance")
                    for sample in measurement.get("samples", []):
                        require(_finite(sample.get("event_ms"), positive=True) and type(sample.get("replays")) is int and sample["replays"] > 0
                                and type(sample.get("calls_per_replay")) is int and sample["calls_per_replay"] > 0, "invalid partial sample")
                        expected_ms = sample["event_ms"] / (sample["replays"] * sample["calls_per_replay"])
                        require(math.isclose(sample.get("per_call_ms", -1), expected_ms, rel_tol=1e-12), "partial sample normalization mismatch")
                    case_execution = False
                    if kind == "controls":
                        require(group.get("quality", {}).get("quality_passed", False) is False, "partial control marked quality pass")
                        control_quality_flags[identifier] = False
                    else:
                        require(group.get("quality_passed", False) is False, "partial comparison marked quality pass")
                    continue
                validate_measurement(measurement)
                referenced = {"A": spec["method_id"], "B": spec["method_id"]} if kind == "controls" else {"A": spec["a"], "B": spec["b"]}
                for label, method_id in referenced.items():
                    batch = methods.get(method_id, {}).get("capture_batch")
                    validate_capture_batch(batch, protocol)
                    require(measurement["captures"][label]["calls_per_replay"] == batch["calls_per_graph"], "measurement replay denominator differs from selected Graph length")
                output_shape = case["shape"][:2] if case["op"] != "gemm" else [case["shape"][0], case["shape"][2]]
                output_dtype = "torch.float16" if case["dtype"] == "fp16" else "torch.bfloat16"
                require(all(capture.get("output_shape") == output_shape and capture.get("output_dtype") == output_dtype
                            for capture in measurement["captures"].values()), "measured output shape/dtype differs from case")
                statistics = summarize_pair(measurement)
                require(group.get("statistics") == statistics, "group statistics differ from raw samples")
                execution = measurement.get("execution_valid") is True
                require(group.get("execution_passed") is execution, "group execution flag drift")
                case_execution &= execution
                if kind == "controls":
                    quality = control_quality(measurement, protocol["quality_gate"])
                    require(group.get("quality") == quality, "control quality differs from raw blocks")
                    control_quality_flags[identifier] = quality["quality_passed"]
                    signatures = (group.get("source_signature_a"), group.get("source_signature_b"))
                    require(valid_hash(signatures[0]) and signatures[0] == signatures[1], "A/A source/grid/options signatures differ")
                    capture = group.get("capture_identity", {})
                    require(bool(capture.get("a")) and bool(capture.get("b")), "control capture identities missing")
                    require((capture["a"] == capture["b"]) == (spec["kind"] == "same_graph"), "control same/separate graph identity mismatch")
                    captures = measurement.get("captures", {})
                    alias = captures.get("B", {}).get("graph_alias_of")
                    require((alias == "A") == (spec["kind"] == "same_graph"), "raw capture graph alias mismatch")
                else:
                    require(group.get("control_ids") == spec["control_ids"], "comparison references wrong controls")
                    quality_passed = all(control_quality_flags.get(k) is True for k in spec["control_ids"])
                    require(group.get("quality_passed") is quality_passed, "comparison control quality flag drift")
                    correctness = all(method_correctness.get(k) is True for k in (spec["a"], spec["b"]))
                    require(group.get("correctness_passed") is correctness, "comparison numerical correctness flag drift")
                    require(group.get("performance_claim_allowed") is (quality_passed and execution and correctness), "unstable or numerically invalid comparison permits performance claim")
                    require(group.get("status") == ("passed" if execution and correctness and quality_passed else "unstable" if execution and correctness else "failed"), "comparison status drift")
        all_executed &= bool(case_execution)
        all_quality &= len(control_quality_flags) == len(case["controls"]) and all(control_quality_flags.values())
    execution_passed = bool(all_executed)
    quality_passed = bool(execution_passed and all_quality)
    require(report.get("execution_passed") is execution_passed and report.get("quality_passed") is quality_passed, "worker execution/quality summary drift")
    return {"run": run, "completed": completed, "integrity_passed": True,
            "execution_passed": execution_passed, "quality_passed": quality_passed,
            "performance_claim_allowed": quality_passed}


def summarize_reports(reports, protocol):
    validate_protocol(protocol)
    require(isinstance(reports, list), "reports must be a list")
    runs = [report.get("run") for report in reports]
    require(len(set(runs)) == len(runs) and set(runs).issubset(protocol["runs"]), "duplicate/unknown workers")
    states = [validate_worker(report, report["run"], protocol) for report in reports]
    processes = [report["process"] for report in reports]
    require(len({p["pid"] for p in processes}) == len(processes) and len({p["uuid"] for p in processes}) == len(processes), "worker processes are not fresh")
    # Input generation is identical across runs, unlike sampling/case orders.
    hashes = {}
    for report in reports:
        for record in report["cases"]:
            if record.get("input_sha256") is None:
                continue
            identifier = record["spec"]["id"]
            require(identifier not in hashes or hashes[identifier] == record["input_sha256"], "cross-process input hash mismatch")
            hashes[identifier] = record["input_sha256"]
    complete = set(runs) == set(protocol["runs"]) and all(s["completed"] for s in states)
    executed = complete and all(s["execution_passed"] for s in states)
    quality = executed and all(s["quality_passed"] for s in states)
    groups = []
    counts = {"methods": 0, "controls": 0, "comparisons": 0, "raw_windows": 0, "partial_measurements": 0, "capture_pilot_windows": 0}
    by_run = {report["run"]: report for report in reports}
    for report in reports:
        for case in report["cases"]:
            counts["methods"] += len(case.get("methods", {}))
            counts["capture_pilot_windows"] += sum(len(attempt.get("single_replay_ms", []))
                for method in case.get("methods", {}).values()
                for attempt in (method.get("capture_batch") or {}).get("attempts", []))
            for kind in ("controls", "comparisons"):
                counts[kind] += len(case.get(kind, {}))
                for group in case.get(kind, {}).values():
                    measurement = group.get("measurement") or {}
                    counts["raw_windows"] += len(measurement.get("samples", []))
                    counts["raw_windows"] += sum(len(w.get("windows", [])) for w in measurement.get("warmup", []))
                    counts["raw_windows"] += sum(len(c.get("pilots", [])) for c in measurement.get("calibration", {}).values())
                    counts["partial_measurements"] += bool(measurement) and measurement.get("execution_valid") is not True
    for case in protocol["cases"]:
        for kind in ("controls", "comparisons"):
            for identifier in case[kind]:
                processes = []
                for run in protocol["runs"]:
                    report = by_run.get(run)
                    row = next((c for c in report["cases"] if c["spec"]["id"] == case["id"]), {}) if report else {}
                    group = row.get(kind, {}).get(identifier, {})
                    median = (group.get("statistics") or {}).get("median_ratio")
                    allowed = group.get("performance_claim_allowed") is True if kind == "comparisons" else False
                    processes.append({"run": run, "pid": report["process"]["pid"] if report else None,
                        "median_ratio": median, "execution_passed": group.get("execution_passed") is True,
                        "quality_passed": (group.get("quality", {}).get("quality_passed") is True if kind == "controls" else group.get("quality_passed") is True),
                        "performance_claim_allowed": allowed})
                ratios = [p["median_ratio"] for p in processes if p["execution_passed"] and p["median_ratio"] is not None]
                groups.append({"case_id": case["id"], "group_id": identifier, "kind": kind,
                    "processes": processes, "statistics": {"aggregation_unit": "process", "ratio_direction": "A/B",
                        "n_processes": len(ratios), "median_ratio": statistics.median(ratios) if ratios else None,
                        "min_ratio": min(ratios) if ratios else None, "max_ratio": max(ratios) if ratios else None},
                    "performance_claim_allowed": kind == "comparisons" and len(ratios) == 3 and all(p["performance_claim_allowed"] for p in processes)})
    return {"schema_version": 3, "cohort_id": protocol["cohort_id"], "mode": protocol["mode"],
            "profile": protocol["profile"], "completed": bool(complete),
            "integrity_passed": True, "execution_passed": bool(executed),
            "quality_passed": bool(quality), "performance_claim_allowed": bool(quality),
            "worker_count": len(reports), "workers": states, "groups": groups, "counts": counts,
            "audit_claim": "offline consistency only; not GPU replication or statistical significance"}
