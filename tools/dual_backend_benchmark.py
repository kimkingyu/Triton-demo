"""Schema 2 dual-backend experiment. Imports stay CPU/stdlib-only until workers.

Never interpret graph replay time as request latency, logical bytes as DRAM
traffic, or PyTorch allocator counters as accounting for external allocations.
"""

import argparse
from collections import defaultdict
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import compiler_benchmark as legacy

ROOT = legacy.ROOT
DTYPES = ("float16", "bfloat16")
METHODS = ("eager", "inductor", "triton_off", "triton_on", "tilelang_off", "tilelang_on")
SETTINGS = {**legacy.SETTINGS, "event_samples": 5, "host_samples": 5}
PRECISION = {"float32_matmul_precision": "highest", "allow_tf32": False,
             "allow_fp16_reduced_precision_reduction": False,
             "allow_bf16_reduced_precision_reduction": False, "allow_fp16_accumulation": False}
METRICS = ("graph", "events", "host")
CSV_FIELDS = ("dtype", "case_index", "workload", "dimensions", "method", "metric",
              "processes", "median_ms", "min_ms", "max_ms")
# Explicit seeds include every installed CUDA distribution from the experiment
# lock: torch's cuda-toolkit extras are not reconstructed by the stdlib metadata
# walker below. Missing optional seeds stay explicitly unavailable, never vanish.
CUDA_DEPENDENCIES = (
    "cuda-bindings", "cuda-pathfinder", "cuda-toolkit", "nvidia-cublas",
    "nvidia-cuda-cccl", "nvidia-cuda-crt", "nvidia-cuda-cupti", "nvidia-cuda-nvcc",
    "nvidia-cuda-nvrtc", "nvidia-cuda-runtime", "nvidia-cudnn-cu13", "nvidia-cufft",
    "nvidia-cufile", "nvidia-curand", "nvidia-cusolver", "nvidia-cusparse",
    "nvidia-cusparselt-cu13", "nvidia-nccl-cu13", "nvidia-nvjitlink",
    "nvidia-nvshmem-cu13", "nvidia-nvtx", "nvidia-nvvm")
DEPENDENCIES = ("torch", "triton", "tilelang", "tvm-ffi", "apache-tvm-ffi", "torch-c-dlpack-ext",
                "liger-kernel", "numpy") + CUDA_DEPENDENCIES
require = legacy.require


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fixed_cases(dtype, suite="dual"):
    require(dtype in DTYPES and suite in ("dual", "dual-stages"), "unknown dtype/suite")
    shapes = [(32, 128, 128), (128, 128, 128), (128, 512, 512),
              (128, 1024, 1024), (64, 1024, 2048), (37, 257, 193)]
    cases = [{"name": "matmul", "dtype": dtype, "dimensions": list(shape)} for shape in shapes]
    if suite == "dual-stages":
        return [{**cases[2], "split": "training"}, {**cases[5], "split": "heldout"}]
    cases.append({"name": "mlp", "dtype": dtype, "dimensions": [64, 128, 128, 64]})
    cases.extend({"name": "ffn", "dtype": dtype, "dimensions": [tokens, hidden, 4 * hidden]}
                 for tokens in (1, 32, 128) for hidden in (1024, 2048))
    for name in ("rms_norm", "swiglu"):
        cases.extend({"name": name, "dtype": dtype, "dimensions": list(shape)}
                     for shape in ((32, 1024), (128, 2048), (37, 257)))
    return cases


def method_specs(case, suite):
    result = {}
    for name in METHODS:
        own = name.startswith(("triton_", "tilelang_"))
        result[name] = {"required": True, "backend_target": name.split("_")[0] if own else None,
                        "fusion": name.endswith("_on") if own else None,
                        "backend_options": {"num_stages": 2} if own else None, "cache": True if own else None}
    if suite == "dual-stages":
        for backend in ("triton", "tilelang"):
            result[backend + "_on_s1"] = {"required": True, "backend_target": backend,
                "fusion": True, "backend_options": {"num_stages": 1}, "cache": True}
    if case["name"] in ("rms_norm", "swiglu"):
        forward = ({"eps": 1e-6, "offset": 0.0, "casting_mode": "gemma", "in_place": False, "row_mode": None}
                   if case["name"] == "rms_norm" else {"gate_multiplier": 1.0, "down_multiplier": 1.0})
        result["liger"] = {"required": False, "backend_target": None, "fusion": None,
                            "backend_options": None, "cache": None, "forward_options": forward}
    return result


def make_protocol(pinned, dependencies, *, cohort_id, parent_pid, suite="dual", settings=None):
    require(suite in ("dual", "dual-stages"), "unknown suite")
    settings = dict(SETTINGS if settings is None else settings)
    require(set(settings) == set(SETTINGS), "unknown/missing timing setting")
    for key, value in settings.items():
        require(type(value) is int and (value >= 0 if key == "replay_warmup" else value >= 1), "invalid timing budget")
    runs = []
    for dtype in DTYPES:
        for rep in range(3):
            seed = 4321 + 10000 * rep + 100000 * DTYPES.index(dtype)
            rng = random.Random(seed)
            specs = []
            for index, case in enumerate(fixed_cases(dtype, suite)):
                methods = method_specs(case, suite)
                preparation = list(methods)
                rng.shuffle(preparation)
                orders = []
                for _ in range(settings["rounds"]):
                    order = list(methods)
                    rng.shuffle(order)
                    orders.append(order)
                specs.append({"index": index, "case": case, "input_seed": 2027 + index,
                              "methods": methods, "preparation_order": preparation, "round_orders": orders})
            runs.append({"name": f"{dtype}_rep{rep + 1:02d}", "dtype": dtype, "repeat_index": rep,
                         "order_seed": seed, "cases": specs})
    return {"schema_version": 2, "suite": suite, "cohort_id": cohort_id, "parent_pid": parent_pid,
        "registered_at_utc": legacy.utc_now(), "python": sys.executable, "repeats_per_dtype": 3,
        "settings": settings, "tolerances": {d: legacy.TOLERANCES[d] for d in DTYPES},
        "precision": dict(PRECISION), "inductor": {"fullgraph": True, "dynamic": False,
            "options": dict(legacy.INDUCTOR_OPTIONS)}, "pinned_sha256": dict(pinned),
        "dependencies": dependencies, "worker_timeout_seconds": 3600, "runs": runs,
        "policy": "Serial fresh processes; all samples/failures retained; no retries/filtering/autotuning; all required methods must pass numerical checks before any case timing.",
        "scope": {"graph": "Warmed CUDA Graph GPU-event interval divided by calls_per_replay; not host latency",
            "events": "Non-Graph CUDA-event interval per one forward call, including dispatch gaps",
            "host": "Synchronized host wall milliseconds per one forward call",
            "cold": "Compile API construction + first call + synchronize wall seconds, not pure JIT; eager reference already ran",
            "cache": "Fresh worker caches; in-process second compile object lookup wall seconds; CUDA driver caches may be warm",
            "memory": "Incremental torch.cuda.max_memory_allocated over synchronized baseline; excludes untracked external/TileLang allocations; not total GPU memory",
            "logical_bytes": "Logical materialized intermediate/output bytes, NOT actual DRAM traffic",
            "dependency_integrity": "Parent complete dependency content hash once; worker complete content verification before/after. Between cases: package metadata availability/version plus inventoried file stat fingerprint; changed stat forces content rehash. Same-stat rewrites only detected by final full content verification; no dependency hashing inside timed intervals.",
            "aggregation": "One median per fresh process; paired ratios within process, no pooled samples",
            "stages": "dual-stages uses fixed training/heldout shapes, fusion-on num_stages 1 versus 2 for BOTH backends with identical timing budgets; no best-of selection"}}


def source_hashes(root=ROOT):
    root = Path(root)
    result = legacy.source_hashes(root)
    for relative in ("tools/compiler_audit.py", "tools/dual_backend_benchmark.py", "tools/dual_backend_audit.py",
                     "requirements.tilelang.lock.txt", "third_party_sources.json"):
        path = root / relative
        if path.is_file():
            result[relative] = digest(path)
    require(bool(result), "no frozen sources")
    return dict(sorted(result.items()))


def dependency_hashes():
    result = {"python": {"path": str(Path(sys.executable).resolve()), "sha256": digest(sys.executable)}, "packages": {}}
    pending = list(DEPENDENCIES)
    hashed = {result["python"]["path"]: result["python"]["sha256"]}
    while pending:
        name = pending.pop(0)
        if name in result["packages"]:
            continue
        try:
            distribution = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = {"available": False}
            continue
        files = {}
        for item in distribution.files or []:
            path = Path(distribution.locate_file(item))
            if path.is_file() and path.suffix not in (".pyc", ".pyo") and "__pycache__" not in path.parts:
                absolute = str(path.resolve())
                if absolute not in hashed:
                    hashed[absolute] = digest(path)
                files[absolute] = hashed[absolute]
        require(bool(files), f"dependency has no hashable files: {name}")
        result["packages"][name] = {"available": True, "version": distribution.version, "files": files}
        # Include installed transitive runtime distributions (CUDA libraries,
        # Inductor's sympy/jinja/networkx, etc.), not only top-level versions.
        # Optional extra-only requirements are not activated by this suite.
        for requirement in distribution.requires or []:
            if "extra" in requirement.partition(";")[2]:
                continue
            match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
            if match:
                dependency = re.sub(r"[-_.]+", "-", match.group(1)).lower()
                try:
                    importlib.metadata.distribution(dependency)
                except importlib.metadata.PackageNotFoundError:
                    continue  # A platform-conditional inactive requirement.
                if dependency not in result["packages"]:
                    pending.append(dependency)
    return result


def dependency_stat_check(expected, previous=None):
    """Cheap inter-case guard; full content hashes remain worker start/end.

    Metadata availability/version and each inventoried file's stat are checked
    every time. A changed stat forces content rehash, never blind memoization.
    Stat cannot detect a malicious same-stat rewrite; the final complete content
    recheck is authoritative. No dependency content reading occurs in timing.
    """
    previous = {} if previous is None else previous
    actual, metadata, rehashed = {}, {}, 0
    pinned = {expected["python"]["path"]: expected["python"]["sha256"]}
    for name, package in expected["packages"].items():
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        require(version == (package["version"] if package["available"] else None), "dependency metadata availability/version drift")
        metadata[name] = version
        pinned.update(package.get("files", {}))
    for filename, sha in pinned.items():
        stat = Path(filename).stat()
        stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        if filename in previous and previous[filename] != stamp:
            rehashed += 1
            require(digest(filename) == sha, "dependency content changed after stat drift")
        actual[filename] = stamp
    fingerprint = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    metadata_hash = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    return actual, {"file_count": len(actual), "stat_sha256": fingerprint,
                    "metadata_sha256": metadata_hash, "changed_stat_content_rechecks": rehashed}


def assert_frozen(protocol):
    require(source_hashes() == protocol["pinned_sha256"], "schema2 source/binary drift")


def snapshot_sources(directory, pinned):
    for relative, expected in pinned.items():
        source = ROOT / relative
        require(digest(source) == expected, "source changed while snapshotting")
        target = directory / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        require(digest(target) == expected, "snapshot copy mismatch")


def validate_protocol(protocol):
    require(protocol["schema_version"] == 2, "not schema2")
    expected = make_protocol(protocol["pinned_sha256"], protocol["dependencies"],
        cohort_id=protocol["cohort_id"], parent_pid=protocol["parent_pid"], suite=protocol["suite"], settings=protocol["settings"])
    for key in ("runs", "settings", "tolerances", "precision", "inductor", "repeats_per_dtype", "worker_timeout_seconds", "scope", "policy"):
        require(protocol[key] == expected[key], f"registered protocol drift: {key}")
    require(type(protocol["parent_pid"]) is int and protocol["parent_pid"] > 0, "invalid parent PID")
    require(bool(protocol["pinned_sha256"]), "missing frozen source manifest")
    for relative, sha in protocol["pinned_sha256"].items():
        require(not Path(relative).is_absolute() and ".." not in Path(relative).parts and valid_hash(sha), "invalid snapshot entry")


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def sample_summary(values):
    require(bool(values) and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values), "invalid positive timing samples")
    values = sorted(values)
    pos = (len(values) - 1) * .95
    lo, hi = math.floor(pos), math.ceil(pos)
    return {"sample_count": len(values), "median_ms": statistics.median(values),
            "p95_ms": values[lo] + (pos - lo) * (values[hi] - values[lo]), "min_ms": values[0], "max_ms": values[-1]}


def validate_dependency_stat(record, dependencies):
    files = {dependencies["python"]["path"]}
    metadata = {}
    for name, package in dependencies["packages"].items():
        files.update(package.get("files", {}))
        metadata[name] = package["version"] if package["available"] else None
    expected = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    require(record["file_count"] == len(files) and record["metadata_sha256"] == expected
            and valid_hash(record["stat_sha256"]) and type(record["changed_stat_content_rechecks"]) is int
            and 0 <= record["changed_stat_content_rechecks"] <= len(files), "dependency stat/metadata guard missing or malformed")


def validate_worker(report, run, protocol, *, pid):
    require(report.get("schema_version") == 2 and report.get("completed") is True, "incomplete/schema-mismatched worker")
    proc = report["process"]
    require(type(pid) is int and pid > 0 and proc["pid"] == pid and pid != protocol["parent_pid"], "worker PID mismatch")
    require(proc["parent_pid"] == protocol["parent_pid"] and isinstance(proc.get("uuid"), str)
            and len(proc["uuid"]) == 32 and all(c in "0123456789abcdef" for c in proc["uuid"]), "worker identity mismatch")
    require(report["settings"] == protocol["settings"] and report["order_seed"] == run["order_seed"], "timing/order drift")
    require(report["source_before"] == protocol["pinned_sha256"] == report["source_after"], "worker source drift")
    require(report["dependencies_before"] == protocol["dependencies"] == report["dependencies_after"], "worker dependency drift")
    for key in ("dependency_stat_before", "dependency_stat_after"):
        validate_dependency_stat(report[key], protocol["dependencies"])
    require(report["precision"] == protocol["precision"], "precision options drift")
    require(len(report["cases"]) == len(run["cases"]), "missing/extra case")
    settings = protocol["settings"]
    fingerprints, passed = [], True
    for record, spec in zip(report["cases"], run["cases"], strict=True):
        require(record["spec"] == spec, "case/order/options drift")
        for key in ("dependency_stat_before", "dependency_stat_after"):
            validate_dependency_stat(record[key], protocol["dependencies"])
        hashes = record["input_sha256"]
        input_count = {"matmul": 3, "mlp": 5, "ffn": 5, "rms_norm": 2, "swiglu": 2}[spec["case"]["name"]]
        require(len(hashes) == input_count and all(valid_hash(h) for h in hashes) and record["input_sha256_after"] == hashes, "input mutation/hash missing")
        fingerprints.append({"case": spec["case"], "seed": spec["input_seed"], "sha256": hashes})
        require(set(record["methods"]) == set(spec["methods"]), "missing/extra method")
        gate = all(record["methods"][name].get("correctness_before", {}).get("passed") is True
                   for name, options in spec["methods"].items() if options["required"])
        require(record["numerical_gate_passed"] is gate, "case numerical gate mismatch")
        for method, row in record["methods"].items():
            options = spec["methods"][method]
            require(row["options"] == options, "method cached/backend/options drift")
            require(row["status"] in ("measured", "failed", "unavailable", "blocked"), "unfinished/unknown method status")
            require(set(row["samples"]) == set(METRICS), "missing raw timing scope")
            # Failed runs retain partial observations too: never let an error
            # status turn malformed raw data into an audit bypass.
            for metric, raw in row["samples"].items():
                budget = settings[{"graph": "samples", "events": "event_samples", "host": "host_samples"}[metric]]
                require(len(raw) <= settings["rounds"] * budget and len({(s["round"], s["sample_index"]) for s in raw}) == len(raw), "invalid partial raw count/duplicates")
                for sample in raw:
                    r, i, order = sample["round"], sample["sample_index"], sample["order"]
                    require(type(r) is type(i) is type(order) is int and 0 <= r < settings["rounds"] and 0 <= i < budget
                            and 0 <= order < len(spec["methods"]) and spec["round_orders"][r][order] == method, "partial raw order/index drift")
                    sample_summary([sample["per_call_ms"]])
                    if metric == "graph":
                        require(type(sample["graph_ms"]) in (int, float) and sample["per_call_ms"] == sample["graph_ms"] / settings["calls_per_replay"], "partial graph division mismatch")
            if row["status"] != "measured":
                require(bool(row.get("error")), "failure without reason")
                passed &= not options["required"]
                if not gate:
                    require(not any(row.get("samples", {}).values()), "timing before required correctness gate")
                continue
            require(gate, "measured despite required numerical failure")
            tolerance = protocol["tolerances"][spec["case"]["dtype"]]
            for key in ("correctness_before", "correctness_after", "post_uncaptured_correctness"):
                require(row[key]["passed"] is True and all(row[key][k] == v for k, v in tolerance.items()), "correctness/tolerance mismatch")
            require(set(row["samples"]) == set(METRICS) == set(row["summary"]), "missing timing scope")
            for metric in METRICS:
                samples = row["samples"][metric]
                budget = settings["samples" if metric == "graph" else metric[:-1] + "_samples" if metric == "events" else "host_samples"]
                require(len(samples) == settings["rounds"] * budget, "raw sample count mismatch")
                require(len({(s["round"], s["sample_index"]) for s in samples}) == len(samples), "duplicate raw sample")
                for sample in samples:
                    r, i, order = sample["round"], sample["sample_index"], sample["order"]
                    require(type(r) is type(i) is type(order) is int and 0 <= r < settings["rounds"] and 0 <= i < budget
                            and 0 <= order < len(spec["methods"]) and spec["round_orders"][r][order] == method, "raw order/index drift")
                    if metric == "graph":
                        require(type(sample["graph_ms"]) in (float, int) and sample["per_call_ms"] == sample["graph_ms"] / settings["calls_per_replay"], "graph division mismatch")
                expected = sample_summary([s["per_call_ms"] for s in samples])
                require(set(row["summary"][metric]) == set(expected) and all(math.isclose(row["summary"][metric][k], v, rel_tol=1e-12, abs_tol=1e-15) for k, v in expected.items()), "raw sample statistics mismatch")
            for key in ("cold_compile_and_first_execution_wall_seconds",):
                require(type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] > 0, "invalid cold wall")
            memory = row["pytorch_allocator"]
            require(all(type(memory[k]) is int and memory[k] >= 0 for k in ("baseline_allocated_bytes", "max_allocated_bytes", "incremental_peak_bytes"))
                    and memory["max_allocated_bytes"] - memory["baseline_allocated_bytes"] == memory["incremental_peak_bytes"], "allocator baseline/max mismatch")
            if options["backend_target"] is None:
                require(row["kernel_count"] is None and row["last_host_dispatch_count"] is None, "unmeasured dispatch count fabricated")
            else:
                require(type(row["kernel_count"]) is int and row["kernel_count"] > 0 and row["last_host_dispatch_count"] == row["kernel_count"], "dispatch count mismatch")
                lookup = row["hot_memory_cache_lookup_wall_seconds"]
                require(row["hot_memory_cache_same_object"] is True and type(lookup) in (int, float)
                        and math.isfinite(lookup) and lookup >= 0, "missing/invalid hot object cache verification")
                compilation = row["compilation"]
                require(compilation["backend_target"] == options["backend_target"] and compilation["backend_options"] == options["backend_options"]
                        and compilation["eager_fallback"] is False, "compilation backend/options/fallback mismatch")
                require(row["artifacts"]["backend_target"] == options["backend_target"] and row["artifacts"]["backend_options"] == options["backend_options"], "artifact backend/options mismatch")
                require(len(row["artifacts"]["units"]) == row["kernel_count"], "artifact unit count mismatch")
                for unit in row["artifacts"]["units"]:
                    require(unit["backend_target"] == options["backend_target"] and valid_hash(unit["files"]["source"]["sha256"]), "cross-backend unit label/source hash mismatch")
    require(report["passed"] is passed, "required-method outcome mismatch")
    return fingerprints


def summarize_reports(reports, expected_processes=6):
    groups, ratios = defaultdict(list), defaultdict(list)
    for report in reports:
        proc = report["process"]
        for record in report["cases"]:
            spec = record["spec"]
            for method, row in record["methods"].items():
                for metric in METRICS:
                    value = row.get("summary", {}).get(metric, {}).get("median_ms") if row["status"] == "measured" else None
                    groups[(spec["case"]["dtype"], spec["index"], method, metric)].append(
                        {"pid": proc["pid"], "uuid": proc["uuid"], "status": row["status"], "median_ms": value, "error": row.get("error")})
            comparisons = [(b, "triton_on") for b in ("eager", "inductor", "triton_off", "tilelang_on")]
            comparisons += [("tilelang_off", "tilelang_on")]
            if "triton_on_s1" in record["methods"]:
                comparisons += [(b + "_on_s1", b + "_on") for b in ("triton", "tilelang")]
            for first, second in comparisons:
                a, b = record["methods"][first], record["methods"][second]
                for metric in METRICS:
                    key = (spec["case"]["dtype"], spec["index"], first + "/" + second, metric)
                    entries = ratios[key]
                    if a["status"] == b["status"] == "measured":
                        entries.append({"pid": proc["pid"], "uuid": proc["uuid"], "value": a["summary"][metric]["median_ms"] / b["summary"][metric]["median_ms"]})
    return {"schema_version": 2, "expected_processes": expected_processes, "valid_reports": len(reports),
        "methods": [{"dtype": d, "case_index": i, "method": method, "metric": metric, "processes": rows,
                     "statistics_ms": legacy.process_statistics([r["median_ms"] for r in rows if r["status"] == "measured"])}
                    for (d, i, method, metric), rows in sorted(groups.items())],
        "paired_ratios": [{"dtype": d, "case_index": i, "comparison": comparison, "metric": metric,
            "processes": rows, "statistics": legacy.process_statistics([r["value"] for r in rows])}
            for (d, i, comparison, metric), rows in sorted(ratios.items())]}


def csv_rows(protocol, summary):
    result = []
    for row in summary["methods"]:
        case = fixed_cases(row["dtype"], protocol["suite"])[row["case_index"]]
        stats = row["statistics_ms"]
        result.append({"dtype": row["dtype"], "case_index": str(row["case_index"]), "workload": case["name"],
            "dimensions": "x".join(map(str, case["dimensions"])), "method": row["method"], "metric": row["metric"],
            "processes": str(stats["n_processes"]), **{k + "_ms": "" if stats[k] is None else str(stats[k]) for k in ("median", "min", "max")}})
    return result


def write_csv(path, protocol, summary):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows(protocol, summary))


def make_inputs(case, seed):
    import torch
    from tensor_compiler.workloads import make_inputs as original_inputs
    if case["name"] in ("matmul", "mlp"):
        return original_inputs(case, seed=seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dtype = getattr(torch, case["dtype"])
    def tensor(shape):
        return torch.randn(shape, dtype=dtype, device="cuda") * .1
    if case["name"] == "rms_norm":
        m, n = case["dimensions"]
        return tensor((m, n)), tensor((n,))
    if case["name"] == "swiglu":
        return tensor(case["dimensions"]), tensor(case["dimensions"])
    m, h, intermediate = case["dimensions"]
    return tensor((m, h)), tensor((h,)), tensor((h, intermediate)), tensor((h, intermediate)), tensor((intermediate, h))


def workload(name):
    from tensor_compiler import workloads
    if name in workloads.WORKLOADS:
        return workloads.WORKLOADS[name]
    return getattr(workloads, {"rms_norm": "rms_norm_workload", "swiglu": "swiglu", "ffn": "ffn"}[name])


def liger_callable(case, inputs):
    # A real forward API, never a substitute eager implementation. Signature and
    # fixed-tolerance output verification are both required before timing.
    import inspect
    if case["name"] == "swiglu":
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction
        inspect.signature(LigerSiLUMulFunction.forward).bind(None, *inputs)
        return lambda: LigerSiLUMulFunction.apply(*inputs)
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    # gemma keeps normalization and weight product in FP32 until output cast;
    # offset=0 avoids Gemma's model-specific (weight + 1) convention.
    args = (*inputs, 1e-6, 0.0, "gemma", False)
    inspect.signature(LigerRMSNormFunction.forward).bind(None, *args)
    return lambda: LigerRMSNormFunction.apply(*args)


def extra_samples(call, metric, count, torch):
    result = []
    for _ in range(count):
        torch.cuda.synchronize()
        if metric == "events":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            output = call()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
        else:
            start = time.perf_counter()
            output = call()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000
        result.append({"per_call_ms": ms})
        del output
    return result


def run_worker(output_dir):
    output_dir = Path(output_dir).resolve()
    require(output_dir.parent.parent == (ROOT / "results" / "dual_backend_benchmark").resolve() and output_dir.is_dir(), "unregistered dual worker directory")
    protocol = json.loads((output_dir.parent / "protocol.json").read_text(encoding="utf-8"))
    validate_protocol(protocol)
    run = next(r for r in protocol["runs"] if r["name"] == output_dir.name)
    require(os.getppid() == protocol["parent_pid"], "worker live parent mismatch")
    report = {"schema_version": 2, "completed": False, "passed": False, "started_at_utc": legacy.utc_now(),
        "process": {"pid": os.getpid(), "parent_pid": os.getppid(), "uuid": uuid.uuid4().hex, "python": sys.executable},
        "settings": protocol["settings"], "order_seed": run["order_seed"], "cases": []}
    target = output_dir / "worker.json"
    try:
        assert_frozen(protocol)
        report["source_before"] = source_hashes()
        report["dependencies_before"] = dependency_hashes()
        require(report["dependencies_before"] == protocol["dependencies"], "dependencies changed before worker")
        dependency_stats, report["dependency_stat_before"] = dependency_stat_check(protocol["dependencies"])
        import torch
        from kernel_lab.measurement import capture_callable, sample_captured, summarize_samples
        from tensor_compiler.compiler import compile_program
        require(torch.cuda.is_available(), "CUDA required")
        torch.set_float32_matmul_precision("highest")
        for name, value in PRECISION.items():
            if name != "float32_matmul_precision" and hasattr(torch.backends.cuda.matmul, name):
                setattr(torch.backends.cuda.matmul, name, value)
        report["precision"] = {name: torch.get_float32_matmul_precision() if name == "float32_matmul_precision" else getattr(torch.backends.cuda.matmul, name, False) for name in PRECISION}
        report["environment"] = {"device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "device_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "unavailable")),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "cache_paths": {k: os.environ.get(k) for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "TILELANG_CACHE_DIR", "TVM_FFI_CACHE_DIR")}}
        settings = protocol["settings"]
        with torch.no_grad():
            for spec in run["cases"]:
                assert_frozen(protocol)
                dependency_stats, stat_before = dependency_stat_check(protocol["dependencies"], dependency_stats)
                case = spec["case"]
                inputs = make_inputs(case, spec["input_seed"])
                fn = workload(case["name"])
                expected = fn(*inputs)
                torch.cuda.synchronize()
                record = {"spec": spec, "input_sha256": [legacy._tensor_hash(t) for t in inputs], "methods": {},
                          "numerical_gate_passed": False, "dependency_stat_before": stat_before}
                report["cases"].append(record)
                calls, programs, captures = {}, {}, {}
                for method, options in spec["methods"].items():
                    record["methods"][method] = {"options": copy.deepcopy(options), "status": "pending", "samples": {m: [] for m in METRICS},
                        "kernel_count": None, "last_host_dispatch_count": None}
                # First construct and numerically check EVERY required method;
                # no capture, replay, event or host sampling before the gate.
                for method in spec["preparation_order"]:
                    row = record["methods"][method]
                    options = row["options"]
                    start = time.perf_counter()
                    try:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        if options["backend_target"]:
                            root = output_dir / "compiler_cache" / f"case{spec['index']:02d}" / method
                            kwargs = {"backend_target": options["backend_target"], "backend_options": options["backend_options"],
                                      "fusion": options["fusion"], "cache": True, "artifact_root": root}
                            program = compile_program(fn, inputs, **kwargs)
                            programs[method] = (program, kwargs)
                            call = lambda p=program, x=inputs: p(*x)
                        elif method == "inductor":
                            compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False, options=dict(legacy.INDUCTOR_OPTIONS))
                            call = lambda f=compiled, x=inputs: f(*x)
                        elif method == "liger":
                            call = liger_callable(case, inputs)
                        else:
                            call = lambda f=fn, x=inputs: f(*x)
                        actual = call()
                        torch.cuda.synchronize()
                        row["cold_compile_and_first_execution_wall_seconds"] = time.perf_counter() - start
                        row["correctness_before"] = legacy._check(actual, expected, case["dtype"])
                        if method in programs:
                            program, kwargs = programs[method]
                            row.update({"kernel_count": program.kernel_count, "last_host_dispatch_count": program.last_launch_count,
                                "logical_materialized_bytes": program.materialized_bytes, "compilation": program.compilation,
                                "artifacts": program.export_artifacts(output_dir / "artifacts" / f"case{spec['index']:02d}" / method)})
                            lookup = time.perf_counter()
                            reused = compile_program(fn, inputs, **kwargs)
                            row["hot_memory_cache_lookup_wall_seconds"] = time.perf_counter() - lookup
                            row["hot_memory_cache_same_object"] = reused is program
                            require(reused is program, "hot cache failed to reuse object")
                        calls[method] = call
                        row["status"] = "ready"
                        del actual
                    except Exception as error:
                        row.update({"status": "unavailable" if isinstance(error, (ImportError, ModuleNotFoundError)) else "failed",
                                    "error": legacy._error(error), "failed_preparation_wall_seconds": time.perf_counter() - start})
                    legacy.write_json(target, report)
                record["numerical_gate_passed"] = all(record["methods"][m].get("correctness_before", {}).get("passed") is True for m, opts in spec["methods"].items() if opts["required"])
                for method, call in calls.items():
                    row = record["methods"][method]
                    if row["status"] != "ready":
                        continue
                    if not record["numerical_gate_passed"]:
                        row.update(status="blocked", error={"message": "required numerical gate failed; case not timed"})
                        continue
                    try:
                        # Memory probe precedes graph allocation and keeps the
                        # call output alive while reading the allocator peak.
                        torch.cuda.synchronize()
                        baseline = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        output = call()
                        torch.cuda.synchronize()
                        maximum = torch.cuda.max_memory_allocated()
                        row["pytorch_allocator"] = {"baseline_allocated_bytes": baseline, "max_allocated_bytes": maximum,
                                                    "incremental_peak_bytes": maximum - baseline}
                        del output
                        captures[method] = capture_callable(call, calls_per_replay=settings["calls_per_replay"], warmup=settings["warmup"])
                    except Exception as error:
                        row.update(status="failed", error=legacy._error(error))
                for r, order in enumerate(spec["round_orders"]):
                    for position, method in enumerate(order):
                        row = record["methods"][method]
                        if row["status"] != "ready":
                            continue
                        try:
                            samples = {"graph": sample_captured(captures[method], samples=settings["samples"], replay_warmup=settings["replay_warmup"]),
                                "events": extra_samples(calls[method], "events", settings["event_samples"], torch),
                                "host": extra_samples(calls[method], "host", settings["host_samples"], torch)}
                            for metric, values in samples.items():
                                row["samples"][metric].extend({**sample, "round": r, "sample_index": i, "order": position} for i, sample in enumerate(values))
                        except Exception as error:
                            row.update(status="failed", error=legacy._error(error))
                    legacy.write_json(target, report)
                for method, row in record["methods"].items():
                    if row["status"] != "ready":
                        continue
                    try:
                        row["correctness_after"] = legacy._check(captures[method].output, expected, case["dtype"])
                        row["post_uncaptured_correctness"] = legacy._check(calls[method](), expected, case["dtype"])
                        row["summary"] = {metric: summarize_samples([s["per_call_ms"] for s in row["samples"][metric]]) for metric in METRICS}
                        row["status"] = "measured"
                    except Exception as error:
                        row.update(status="failed", error=legacy._error(error))
                record["input_sha256_after"] = [legacy._tensor_hash(t) for t in inputs]
                require(record["input_sha256"] == record["input_sha256_after"], "input mutated")
                assert_frozen(protocol)
                dependency_stats, record["dependency_stat_after"] = dependency_stat_check(protocol["dependencies"], dependency_stats)
                legacy.write_json(target, report)
                del calls, programs, captures, expected, inputs
        assert_frozen(protocol)
        report["source_after"] = source_hashes()
        dependency_stats, report["dependency_stat_after"] = dependency_stat_check(protocol["dependencies"], dependency_stats)
        report["dependencies_after"] = dependency_hashes()
        require(report["dependencies_after"] == protocol["dependencies"], "dependencies changed during worker")
        report["passed"] = all(c["methods"][m]["status"] == "measured" for c in report["cases"] for m, opts in c["spec"]["methods"].items() if opts["required"])
        report["completed"] = True
    except Exception as error:
        report["fatal_error"] = legacy._error(error)
    report["finished_at_utc"] = legacy.utc_now()
    legacy.write_json(target, report)
    return 0 if report["completed"] and report["passed"] else 1


def run_parent(suite="dual", settings=None):
    from tensor_compiler.toolchain import ensure_tool
    ensure_tool()
    cohort_id = legacy.dt.datetime.now(legacy.dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid.uuid4().hex
    directory = (ROOT / "results" / "dual_backend_benchmark" / cohort_id).resolve()
    require(directory.is_relative_to(ROOT.resolve()), "output outside project")
    directory.mkdir(parents=True, exist_ok=False)
    pinned, dependencies = source_hashes(), dependency_hashes()
    snapshot_sources(directory, pinned)
    legacy.write_json(directory / "dependency_snapshot.json", dependencies)
    protocol = make_protocol(pinned, dependencies, cohort_id=cohort_id, parent_pid=os.getpid(), suite=suite, settings=settings)
    legacy.write_json(directory / "protocol.json", protocol)
    reports, fingerprints, executions = [], {}, []
    passed = True
    for original in protocol["runs"]:
        run = copy.deepcopy(original)
        executions.append(run)
        output = directory / run["name"]
        output.mkdir(exist_ok=False)
        try:
            assert_frozen(protocol)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            for key, folder in (("TRITON_CACHE_DIR", "triton_cache"), ("TORCHINDUCTOR_CACHE_DIR", "inductor_cache"),
                                ("CUDA_CACHE_PATH", "cuda_cache"), ("TILELANG_CACHE_DIR", "tilelang_cache"), ("TVM_FFI_CACHE_DIR", "tvm_ffi_cache")):
                env[key] = str(output / folder)
            command = [sys.executable, str(ROOT / "tools" / "compiler_benchmark.py"), "--suite", suite, "--worker", "--output-dir", str(output)]
            run.update(status="running", command=command, started_at_utc=legacy.utc_now())
            legacy.write_json(directory / "execution.json", {"completed": False, "passed": False, "runs": executions})
            with (output / "stdout.log").open("w", encoding="utf-8") as stdout, (output / "stderr.log").open("w", encoding="utf-8") as stderr:
                child = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
                run["pid"] = child.pid
                try:
                    run["returncode"] = child.wait(timeout=protocol["worker_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=30)
                    raise RuntimeError("registered worker timed out; no retry")
            assert_frozen(protocol)
            report = json.loads((output / "worker.json").read_text(encoding="utf-8"))
            current = validate_worker(report, original, protocol, pid=child.pid)
            require(run["dtype"] not in fingerprints or fingerprints[run["dtype"]] == current, "same-case input differs between processes")
            fingerprints[run["dtype"]] = current
            require(all(r["process"]["pid"] != child.pid and r["process"]["uuid"] != report["process"]["uuid"] for r in reports), "PID/UUID reused")
            reports.append(report)
            run["status"] = "passed" if report["passed"] and run["returncode"] == 0 else "required_method_failed"
        except Exception as error:
            run.update(status="invalid_or_failed", error=legacy._error(error))
        passed &= run["status"] == "passed"
        run["finished_at_utc"] = legacy.utc_now()
        legacy.write_json(directory / "execution.json", {"completed": False, "passed": passed, "runs": executions})
        summary = {"passed": passed, **summarize_reports(reports)}
        legacy.write_json(directory / "summary.json", summary)
        write_csv(directory / "summary.csv", protocol, summary)
    legacy.write_json(directory / "execution.json", {"completed": True, "passed": passed, "runs": executions})
    print(str(directory))
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("dual", "dual-stages"), default="dual")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    for name in SETTINGS:
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=SETTINGS[name])
    args = parser.parse_args(argv)
    if args.repeats != 3:
        parser.error("schema2 fixes exactly three fresh processes per dtype")
    for name in SETTINGS:
        value = getattr(args, name)
        if value < (0 if name == "replay_warmup" else 1):
            parser.error("invalid preregistered timing budget: " + name)
    if args.worker:
        if args.output_dir is None:
            parser.error("--worker requires --output-dir")
        return run_worker(args.output_dir)
    if args.output_dir is not None:
        parser.error("--output-dir is worker-only")
    return run_parent(args.suite, {name: getattr(args, name) for name in SETTINGS})


if __name__ == "__main__":
    raise SystemExit(main())
