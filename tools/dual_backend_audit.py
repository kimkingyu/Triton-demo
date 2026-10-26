"""Read-only schema2 arithmetic/artifact audit; stdlib only, never starts CUDA.

Checks the cohort's frozen source snapshot, not today's working tree. This is an
integrity audit, not independent replication, a signature or proof of GPU timing.
"""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import dual_backend_benchmark as benchmark

require = benchmark.require


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_path(cohort, value):
    path = Path(value)
    if not path.is_absolute():
        path = cohort / path
    path = path.resolve()
    require(path.is_relative_to(cohort.resolve()) and path.is_file(), "missing artifact or path escapes cohort")
    return path


def verify_file(cohort, info):
    path = checked_path(cohort, info["path"])
    require(benchmark.valid_hash(info["sha256"]) and benchmark.digest(path) == info["sha256"], "artifact hash mismatch")
    require(type(info["bytes"]) is int and path.stat().st_size == info["bytes"] and info["bytes"] > 0, "artifact byte count mismatch")
    return path


def verify_snapshot(cohort, protocol):
    snapshot = cohort / "source_snapshot"
    actual = {p.relative_to(snapshot).as_posix(): benchmark.digest(p) for p in snapshot.rglob("*") if p.is_file()}
    require(actual == protocol["pinned_sha256"], "frozen source/binary snapshot missing, changed or extended")
    require({"tools/compiler_benchmark.py", "tools/compiler_audit.py", "tools/dual_backend_benchmark.py",
             "tools/dual_backend_audit.py", "kernel_lab/measurement.py", ".build/tensor_compiler/tcg-opt"}.issubset(actual), "schema2 source/tool snapshot incomplete")
    dependencies = load(cohort / "dependency_snapshot.json")
    require(dependencies == protocol["dependencies"], "frozen dependency manifest mismatch")
    require(benchmark.valid_hash(dependencies["python"]["sha256"]), "missing Python binary hash")
    require(set(benchmark.DEPENDENCIES).issubset(dependencies["packages"]), "incomplete dependency inventory")
    for name, package in dependencies["packages"].items():
        if not package["available"]:
            require(package == {"available": False}, "inconsistent unavailable package")
            continue
        require(bool(package["version"]) and bool(package["files"]) and all(benchmark.valid_hash(h) for h in package["files"].values()), "missing dependency source/binary hashes")
    return len(actual)


def verify_fusion_schedule(optimized, schedule, enabled):
    """Fusion-on permits zero regions; exported units must match actual IR.

    The frozen optimizer emits generic MLIR with one non-nested fusion region
    per multi-node unit (buildFusion requires at least two operations). Compare
    kind, ordered node IDs and domain, not merely a substring or the enable flag.
    """
    regions, current = [], None
    for line in optimized.splitlines():
        if '"tcg.fusion"' in line:
            require(current is None, "nested or malformed fusion IR")
            current = {"nodes": []}
        if current is not None:
            current["nodes"].extend(re.findall(r'\bid\s*=\s*"([^"]+)"', line))
            if "})" in line:
                kind = re.search(r'\bkind\s*=\s*"([^"]+)"', line)
                domain = re.search(r'\bdomain_shape\s*=\s*array<i64:\s*([^>]*)>', line)
                require(kind is not None and domain is not None and len(current["nodes"]) >= 2, "incomplete fusion region metadata")
                regions.append((kind.group(1), tuple(current["nodes"]), tuple(int(v.strip()) for v in domain.group(1).split(","))))
                current = None
    require(current is None, "unterminated fusion IR")
    units = schedule["units"]
    expected = []
    for unit in units:
        require(isinstance(unit["nodes"], list) and bool(unit["nodes"]), "empty schedule unit")
        if len(unit["nodes"]) > 1:
            expected.append((unit["kind"], tuple(unit["nodes"]), tuple(unit["domain_shape"])))
    require(enabled or (not regions and not expected), "fusion-disabled method contains fused IR/schedule")
    require(regions == expected, "actual fusion regions differ from executable schedule")


def verify_artifacts(cohort, row, options, protocol):
    artifacts = row["artifacts"]
    require(artifacts["compilation"] == row["compilation"], "artifact compilation manifest mismatch")
    for key in ("kernel_count", "last_host_dispatch_count", "logical_materialized_bytes"):
        require(artifacts[key] == row[key], "artifact dispatch/logical byte mismatch")
    compilation = row["compilation"]
    identity = compilation["identity"]
    require(identity["backend_target"] == options["backend_target"] and identity["backend_options"] == options["backend_options"]
            and identity["fusion"] is options["fusion"], "cache identity backend/fusion/options mismatch")
    require(identity["optimizer_sha256"] == protocol["pinned_sha256"][".build/tensor_compiler/tcg-opt"], "optimizer identity differs from frozen binary")
    frozen = cohort / "source_snapshot"
    python_digest, cpp_digest = hashlib.sha256(), hashlib.sha256()
    for path in sorted((frozen / "tensor_compiler").glob("*.py")):
        python_digest.update(path.name.encode())
        python_digest.update(path.read_bytes())
    for path in sorted(p for p in (frozen / "compiler").rglob("*") if p.is_file() and p.suffix in (".cpp", ".h", ".td", ".txt", ".cmake")):
        cpp_digest.update(path.relative_to(frozen).as_posix().encode())
        cpp_digest.update(path.read_bytes())
    require(identity["python_source_sha256"] == python_digest.hexdigest()
            and identity["cpp_source_sha256"] == cpp_digest.hexdigest(), "compiler source identity differs from frozen snapshot")
    packages = protocol["dependencies"]["packages"]
    for name, version in identity["backend_versions"].items():
        require(name in packages and (packages[name].get("version") if packages[name]["available"] else None) == version, "backend dependency version differs from frozen inventory")
    require(identity["torch"] == packages["torch"]["version"] and identity["triton"] == packages["triton"]["version"], "torch/triton version drift")
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(hashlib.sha256(encoded).hexdigest() == compilation["cache_key"], "cache identity hash mismatch")
    require(compilation["disk_artifact_reused"] is False, "fresh worker unexpectedly reused disk compiler artifact")
    origin = checked_path(cohort, Path(compilation["artifact_directory"]) / "cache_manifest.json")
    cache_manifest = load(origin)
    require(cache_manifest["identity"] == identity, "disk cache identity mismatch")
    schedule_path = origin.parent / "ir" / "schedule.json"
    require(benchmark.digest(schedule_path) == cache_manifest["schedule_sha256"], "cached schedule hash mismatch")
    schedule = load(schedule_path)
    files = 0
    for info in artifacts["compiler_ir_files"].values():
        verify_file(cohort, info)
        files += 1
    require({"ir/optimized.mlir", "ir/schedule.json", "graph.json"}.issubset(artifacts["compiler_ir_files"]), "missing compiler IR/graph/schedule")
    exported_schedule = checked_path(cohort, artifacts["compiler_ir_files"]["ir/schedule.json"]["path"])
    require(load(exported_schedule) == schedule, "exported executable schedule differs from cache")
    require([(u["id"], u["kind"]) for u in schedule["units"]] == [(u["id"], u["kind"]) for u in artifacts["units"]], "executed unit identity/kind differs from schedule")
    graph_path = checked_path(cohort, artifacts["compiler_ir_files"]["graph.json"]["path"])
    require(load(graph_path) == identity["graph"], "captured graph differs from cache identity")
    optimized = checked_path(cohort, artifacts["compiler_ir_files"]["ir/optimized.mlir"]["path"]).read_text(encoding="utf-8")
    verify_fusion_schedule(optimized, schedule, options["fusion"])
    ids = set()
    for unit in artifacts["units"]:
        require(unit["id"] not in ids, "duplicate executable unit")
        ids.add(unit["id"])
        require(unit["backend_target"] == options["backend_target"], "cross-backend unit label")
        for info in unit["files"].values():
            verify_file(cohort, info)
            files += 1
        source_path = checked_path(cohort, unit["files"]["source"]["path"])
        source = source_path.read_text(encoding="utf-8")
        imports = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imports.extend(item.name for item in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        target = options["backend_target"]
        other = "triton" if target == "tilelang" else "tilelang"
        require(any(n == target or n.startswith(target + ".") for n in imports)
                and not any(n == other or n.startswith(other + ".") for n in imports), "compiled source imports wrong backend")
        require(bool(unit.get("resources")), "missing actual resource facts")
        if target == "triton":
            require(bool(unit.get("resource_scope")), "missing Triton resource provenance")
            require({"source", "ttir", "ttgir", "llir", "ptx", "cubin"}.issubset(unit["files"]), "missing real Triton compilation stages")
            if unit["kind"] == "matmul":
                require(unit["options"]["num_stages"] == options["backend_options"]["num_stages"], "Triton stage count drift")
            require(unit["resources"]["n_regs_driver_reported"] > 0, "missing actual driver resources")
        else:
            require(not {"ttir", "ttgir"}.intersection(unit["files"]), "TileLang falsely labeled Triton IR")
            require({"cuda", "tilelang_ir"}.issubset(unit["files"]), "TileLang has no actual generated CUDA/IR")
            require(unit["options"]["num_stages"] == options["backend_options"]["num_stages"], "TileLang stage count drift")
            resources = unit["resources"]
            require(resources["execution_backend"] == "tvm_ffi" and "cuda" in resources["target"]
                    and resources["tilelang_version"] == packages["tilelang"]["version"], "TileLang executed runtime/target/version mismatch")
        export_manifest = source_path.parent.parent / "compiled_artifacts.json"
        require(load(export_manifest) == artifacts, "export manifest differs from worker artifact record")
    return files


def verify(cohort, *, suite=None):
    cohort = Path(cohort).resolve()
    require(cohort.is_dir(), "missing cohort")
    protocol, execution, summary = (load(cohort / name) for name in ("protocol.json", "execution.json", "summary.json"))
    benchmark.validate_protocol(protocol)
    require(suite is None or protocol["suite"] == suite, "requested suite differs from frozen cohort")
    frozen = verify_snapshot(cohort, protocol)
    require(execution.get("completed") is True and len(execution["runs"]) == len(protocol["runs"]) == 6, "missing/incomplete registered workers")
    reports, fingerprints, pids, uuids, env = [], {}, set(), set(), None
    files, samples = 0, 0
    passed = True
    for actual, registered in zip(execution["runs"], protocol["runs"], strict=True):
        require(all(actual[k] == v for k, v in registered.items()), "execution dropped/reordered registered worker")
        require(actual["status"] in ("passed", "required_method_failed"), "unvalidated registered worker")
        report = load(cohort / registered["name"] / "worker.json")
        current = benchmark.validate_worker(report, registered, protocol, pid=actual["pid"])
        require(actual["pid"] not in pids and report["process"]["uuid"] not in uuids, "worker PID/UUID reused")
        pids.add(actual["pid"])
        uuids.add(report["process"]["uuid"])
        dtype = registered["dtype"]
        require(dtype not in fingerprints or fingerprints[dtype] == current, "same-case input differs between workers")
        fingerprints[dtype] = current
        environment = {k: v for k, v in report["environment"].items() if k != "cache_paths"}
        require(env is None or env == environment, "GPU/runtime environment drift")
        env = environment
        require((actual["status"] == "passed") is (report["passed"] and actual["returncode"] == 0), "worker exit/status mismatch")
        require(actual["returncode"] == (0 if report["passed"] else 1), "unexpected worker exit code")
        passed &= report["passed"]
        reports.append(report)
        for record in report["cases"]:
            for method, row in record["methods"].items():
                if row["status"] == "measured":
                    samples += sum(len(v) for v in row["samples"].values())
                    if row["options"]["backend_target"]:
                        files += verify_artifacts(cohort, row, record["spec"]["methods"][method], protocol)
    expected = {"passed": passed, **benchmark.summarize_reports(reports)}
    require(summary == expected and execution["passed"] is passed, "summary dropped failures/processes or changed statistics/paired ratios")
    with (cohort / "summary.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == list(benchmark.CSV_FIELDS), "CSV schema mismatch")
        require(list(reader) == benchmark.csv_rows(protocol, expected), "CSV differs from raw-sample recomputation")
    # Valid retained failure cohorts can be inspected, but never certified passed.
    require(passed, "required method failed: retained cohort is not a passing measurement")
    return {"schema_version": 2, "cohort_id": protocol["cohort_id"], "suite": protocol["suite"], "passed": True,
        "valid_processes": len(reports), "frozen_files_verified": frozen, "artifact_files_verified": files,
        "raw_samples_verified": samples, "auditor_sha256": benchmark.digest(Path(__file__)),
        "scope": "Read-only frozen-snapshot/raw-sample/artifact integrity audit, not GPU replication; dependency inventory hashes are recorded, not reinstalled; no current-tree equality requirement"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.cohort), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
