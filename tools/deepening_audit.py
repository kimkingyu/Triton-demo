"""Read-only schema3 consistency audit. No GPU imports, execution or reinstall.

Frozen files are data, never executable audit helpers. The trusted checkout's
stdlib-only protocol/paired helpers recompute all arithmetic and quality gates.
"""

import argparse
import ast
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import deepening_protocol as contract

require = contract.require


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_path(cohort, value):
    root = Path(cohort).resolve()
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    require(path.is_relative_to(root) and path.is_file(), "missing artifact or path escapes cohort")
    return path


def verify_file(cohort, info):
    require(isinstance(info, dict) and contract.valid_hash(info.get("sha256")), "missing file SHA256")
    path = checked_path(cohort, info["path"])
    require(contract.digest(path) == info["sha256"], "artifact hash mismatch")
    require(type(info.get("bytes")) is int and info["bytes"] > 0 and path.stat().st_size == info["bytes"], "artifact byte count mismatch")
    return path


def verify_snapshot(cohort, protocol):
    root = Path(cohort).resolve()
    frozen = root / "source_snapshot"
    require(frozen.is_dir(), "source snapshot missing")
    actual = {p.relative_to(frozen).as_posix(): contract.digest(p) for p in frozen.rglob("*") if p.is_file()}
    require(actual == protocol["pinned"], "frozen source snapshot missing, changed or extended")
    for p in frozen.rglob("*"):
        require(p.resolve().is_relative_to(frozen.resolve()), "snapshot symlink escapes cohort")
    require(load(root / "dependency_snapshot.json") == protocol["dependencies"], "dependency snapshot differs from protocol")
    contract.validate_dependencies(protocol["dependencies"])
    locks = protocol["dependencies"]["locks"]
    for name in ("requirements.lock.txt", "requirements.tilelang.lock.txt"):
        require(locks[name]["sha256"] == protocol["pinned"][name], "dependency lock hash differs from source snapshot")
    optimizer = protocol["pinned"][".build/tensor_compiler/tcg-opt"]
    require(any(info["sha256"] == optimizer for info in protocol["dependencies"]["binaries"].values()), "frozen optimizer absent from dependency binaries")
    return len(actual)


def _source_identity(cohort):
    frozen = Path(cohort) / "source_snapshot"
    python_hash, cpp_hash = hashlib.sha256(), hashlib.sha256()
    for path in sorted((frozen / "tensor_compiler").glob("*.py")):
        python_hash.update(path.name.encode())
        python_hash.update(path.read_bytes())
    for path in sorted(p for p in (frozen / "compiler").rglob("*") if p.is_file() and p.suffix in (".cpp", ".h", ".td", ".txt", ".cmake")):
        cpp_hash.update(path.relative_to(frozen).as_posix().encode())
        cpp_hash.update(path.read_bytes())
    return python_hash.hexdigest(), cpp_hash.hexdigest()


def _fusion(optimized, schedule):
    # Fusion-on can legitimately have zero fusion regions (e.g. RMSNorm).
    import re
    regions, current = [], None
    for line in optimized.splitlines():
        if '"tcg.fusion"' in line:
            require(current is None, "nested fusion region")
            current = []
        if current is not None:
            current.extend(re.findall(r'\bid\s*=\s*"([^"]+)"', line))
            if "})" in line:
                kind = re.search(r'\bkind\s*=\s*"([^"]+)"', line)
                domain = re.search(r'\bdomain_shape\s*=\s*array<i64:\s*([^>]*)>', line)
                require(kind and domain and len(current) >= 2, "malformed fusion metadata")
                regions.append((kind.group(1), current, [int(v.strip()) for v in domain.group(1).split(",")]))
                current = None
    require(current is None, "unterminated fusion metadata")
    expected = [(u["kind"], u["nodes"], u["domain_shape"]) for u in schedule["units"] if len(u["nodes"]) > 1]
    require(regions == expected, "fusion IR differs from executable schedule")


def _gemm_source(source, backend, decision):
    # Comments/string literals cannot serve as evidence for executable tiling.
    parsed = ast.parse(source)
    source = ast.unparse(parsed)
    executable = "".join(ast.unparse(node) for node in ast.walk(parsed)
                         if isinstance(node, (ast.Call, ast.BinOp, ast.For)))
    compact = "".join(executable.split())
    bm, bn, bk = (decision[k] for k in ("BM", "BN", "BK"))
    if backend == "triton":
        tokens = ("tl.program_id(0) * BM", "tl.program_id(1) * BN", "tl.arange(0, BK)",
                  "tl.zeros((BM, BN)", f'tl.cdiv({decision["K"]}, BK)', "block * BK")
    else:
        tokens = (f'T.Kernel({math.ceil(decision["M"] / bm)}, {math.ceil(decision["N"] / bn)}, threads=128)',
                  f'T.alloc_shared(({bm}, {bk})', f'T.alloc_shared(({bk}, {bn})',
                  f'T.alloc_fragment(({bm}, {bn})',
                  f'T.Pipelined({math.ceil(decision["K"] / bk)}, num_stages=2)',
                  f"bx * {bm}", f"by * {bn}", f"block * {bk}")
    require(all("".join(token.split()) in compact for token in tokens), "generated GEMM source disagrees with tile/loop/launch decision")


def verify_artifacts(cohort, method, spec, case, protocol):
    artifacts, compilation = method["artifacts"], method["compilation"]
    contract.validate_gemm_plan(compilation, spec, case)
    require(artifacts.get("compilation") == compilation and artifacts.get("backend_target") == spec["backend"]
            and artifacts.get("backend_options") == spec["backend_options"], "artifact compilation/backend mismatch")
    identity = compilation["identity"]
    python_hash, cpp_hash = _source_identity(cohort)
    require(identity.get("python_source_sha256") == python_hash and identity.get("cpp_source_sha256") == cpp_hash,
            "compiled source identity differs from frozen snapshot")
    require(identity.get("optimizer_sha256") == protocol["pinned"][".build/tensor_compiler/tcg-opt"], "optimizer identity drift")
    packages = protocol["dependencies"]["packages"]
    for name in ("torch", "triton"):
        require(identity.get(name) == packages[name].get("version"), "compiled dependency version drift")
    for name, version in identity.get("backend_versions", {}).items():
        require(name in packages and version == packages[name].get("version"), "compiled backend dependency drift")
    files, paths = 0, {}
    ir = artifacts.get("compiler_ir_files", {})
    require({"ir/optimized.mlir", "ir/schedule.json", "graph.json"}.issubset(ir), "missing compiler IR/graph/schedule")
    for name, info in ir.items():
        paths[name] = verify_file(cohort, info)
        files += 1
    schedule = load(paths["ir/schedule.json"])
    require(load(paths["graph.json"]) == identity.get("graph"), "exported graph differs from identity")
    _fusion(paths["ir/optimized.mlir"].read_text(encoding="utf-8"), schedule)
    units = artifacts.get("units", [])
    require([(u["id"], u["kind"]) for u in units] == [(u["id"], u["kind"]) for u in schedule["units"]], "executed units differ from schedule")
    require(artifacts.get("kernel_count") == len(units) and bool(units), "kernel count mismatch")
    decisions = {d["unit_id"]: d for d in compilation["gemm_plan"]["decisions"]}
    require(len(decisions) == len(compilation["gemm_plan"]["decisions"]), "duplicate GEMM unit decisions")
    found_decisions = set()
    for unit in units:
        require(unit.get("backend_target") == spec["backend"], "cross-backend unit label")
        require("source" in unit.get("files", {}), "missing generated source")
        for info in unit["files"].values():
            verify_file(cohort, info)
            files += 1
        source_path = checked_path(cohort, unit["files"]["source"]["path"])
        source = source_path.read_text(encoding="utf-8")
        imports = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        backend, other = spec["backend"], "tilelang" if spec["backend"] == "triton" else "triton"
        require(any(name == backend or name.startswith(backend + ".") for name in imports)
                and not any(name == other or name.startswith(other + ".") for name in imports), "generated source imports wrong backend")
        decision = decisions.get(unit["id"])
        require(unit.get("gemm_decision") == decision, "exported GEMM decision differs from compilation")
        if decision is not None:
            found_decisions.add(unit["id"])
            for key in ("BM", "BN", "BK", "num_stages"):
                require(unit.get("options", {}).get(key) == decision[key], "actual GEMM launch tile/stages mismatch")
            key = "num_warps" if backend == "triton" else "threads"
            require(unit["options"].get(key) == decision[key], "actual GEMM launch threads mismatch")
            require(unit.get("grid") == [math.ceil(decision["M"] / decision["BM"]), math.ceil(decision["N"] / decision["BN"])], "actual GEMM grid mismatch")
            _gemm_source(source, backend, decision)
    require(found_decisions == set(decisions), "GEMM decision has no executed unit")
    return files


def _load_reports(root, summary):
    names = summary.get("reports", [f"worker_{run}.json" for run in (1, 2, 3)])
    require(isinstance(names, list) and len(set(names)) == len(names)
            and all(name in ("worker_1.json", "worker_2.json", "worker_3.json") for name in names), "invalid worker file index")
    existing = {p.name for p in Path(root).glob("worker_*.json") if p.stem[7:].isdigit()}
    require(set(names) == existing, "worker index omits or invents a saved report")
    reports = []
    for name in names:
        path = checked_path(root, name)
        report = load(path)
        require(name == f'worker_{report.get("run")}.json', "worker file name/run mismatch")
        reports.append(report)
    return reports


def verify_reference(cohort, reference, protocol, kind, seen=None):
    require(contract._reference(reference), "invalid cohort reference")
    path = Path(reference["path"])
    if not path.is_absolute():
        path = Path(cohort) / path
    path = path.resolve()
    require(path.is_file() and contract.digest(path) == reference["sha256"], "referenced summary hash mismatch")
    target_protocol = load(path.parent / "protocol.json")
    require(target_protocol["cohort_id"] == reference["cohort_id"] and target_protocol["cohort_id"] != protocol["cohort_id"], "referenced cohort identity mismatch")
    require(target_protocol["pinned"] == protocol["pinned"] and target_protocol["dependencies"] == protocol["dependencies"], "referenced cohort source/dependencies differ")
    target = audit_cohort(path.parent, summary_path=path, _seen=seen)
    if kind == "gate":
        require(target_protocol["mode"] == "stability" and all(target[k] is True for k in ("completed", "integrity_passed", "execution_passed", "quality_passed")), "schedule gate is not a complete passing stability cohort")
        require(target_protocol["profile"] == protocol["profile"], "schedule measurement profile differs from its stability gate")
        if protocol["profile"] == "extended":
            require(target_protocol["previous_ref"] == protocol["previous_ref"], "schedule extended did not inherit gate's failed-base reference")
    else:
        require(target_protocol["mode"] == "stability" and target_protocol["profile"] == "base"
                and target["completed"] is True and target["execution_passed"] is True and target["quality_passed"] is False,
                "extended may only follow its completed quality-failing base cohort")
    return target


def verify_execution(cohort, protocol, reports):
    execution = load(Path(cohort) / "execution.json")
    require(execution.get("schema_version") == 3 and execution.get("cohort_id") == protocol["cohort_id"]
            and execution.get("parent") == protocol["parent"] and execution.get("completed") is True,
            "parent execution record incomplete/mismatched")
    launches = execution.get("runs", [])
    require(isinstance(launches, list) and [item.get("run") for item in launches] == protocol["runs"][:len(launches)], "parent launch order is not serial run order")
    indexed = {report["run"]: report for report in reports}
    require(set(indexed).issubset({item["run"] for item in launches}), "worker lacks parent spawn record")
    previous_end, pids = None, set()
    for launch in launches:
        pid = launch.get("pid")
        require(type(pid) is int and pid > 0 and pid not in pids and pid != protocol["parent"]["pid"], "parent spawn PID invalid/reused")
        pids.add(pid)
        require(type(launch.get("budget_seconds")) in (int, float) and 0 < launch["budget_seconds"] <= protocol["budgets"]["worker_seconds"], "worker spawn budget exceeds protocol")
        command = launch.get("command")
        require(isinstance(command, list) and bool(command) and command[0] == protocol["parent"]["python"] and all(isinstance(arg, str) for arg in command), "parent spawn command mismatch")
        start, end = (datetime.fromisoformat(launch[key].replace("Z", "+00:00")) for key in ("started_at_utc", "finished_at_utc"))
        require(start.tzinfo is not None and end.tzinfo is not None and end >= start and (previous_end is None or start >= previous_end), "workers overlap or have invalid timestamps")
        previous_end = end
        code = launch.get("returncode")
        require(type(code) is int, "worker return code missing")
        status = launch.get("status")
        require(status in ("passed", "unstable", "failed", "timeout", "missing_report"), "parent execution status invalid or still running")
        require((status == "passed" and code == 0) or (status == "unstable" and code == 2)
                or (status in ("failed", "timeout", "missing_report") and code not in (0, 2)), "parent status contradicts return code")
        report = indexed.get(launch["run"])
        if report is not None:
            state = contract.validate_worker(report, launch["run"], protocol, pid)
            expected_code = 0 if state["execution_passed"] and state["quality_passed"] else 2 if state["execution_passed"] else 1
            require(code == expected_code or (not state["completed"] and code not in (0, 2)), "parent return code contradicts worker state")
        else:
            require(code not in (0, 2), "successful parent launch has no worker report")
    return True


def audit_cohort(cohort, *, summary_path=None, _seen=None):
    root = Path(cohort).resolve()
    seen = set() if _seen is None else set(_seen)
    require(root not in seen, "cyclic cohort reference")
    seen.add(root)
    protocol = load(root / "protocol.json")
    contract.validate_protocol(protocol)
    source_files = verify_snapshot(root, protocol)
    saved = load(summary_path or root / "summary.json")
    reports = _load_reports(root, saved)
    computed = contract.summarize_reports(reports, protocol)
    verify_execution(root, protocol, reports)
    for key, value in computed.items():
        require(saved.get(key) == value, "cohort summary drift: " + key)
    # A missing worker is an incomplete execution, never a complete pass.
    if not computed["completed"]:
        require(not computed["execution_passed"] and not computed["quality_passed"], "missing worker marked pass")
    files = 0
    for report in reports:
        for case in report["cases"]:
            for identifier, method in case.get("methods", {}).items():
                spec = case["spec"]["methods"][identifier]
                if spec["backend"] in contract.BACKENDS and method.get("artifacts"):
                    files += verify_artifacts(root, method, spec, case["spec"], protocol)
            for control in case.get("controls", {}).values():
                if (control.get("measurement") or {}).get("execution_valid") is True:
                    method = case["methods"][control["spec"]["method_id"]]
                    expected = contract.source_signature(method["artifacts"])
                    require(control["source_signature_a"] == expected and control["source_signature_b"] == expected,
                            "A/A signature differs from executable source/grid/options")
    if protocol["profile"] == "extended":
        verify_reference(root, protocol["previous_ref"], protocol, "previous", seen)
    if protocol["mode"] == "schedule":
        verify_reference(root, protocol["gate_ref"], protocol, "gate", seen)
    return {**computed, "source_files_verified": source_files, "artifact_files_verified": files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit_cohort(args.cohort)
        print(json.dumps(result, sort_keys=True))
    except (ValueError, KeyError, OSError, TypeError, json.JSONDecodeError) as error:
        print(json.dumps({"integrity_passed": False, "error": str(error)}, sort_keys=True))
        return 1
    return 0 if result["completed"] and result["execution_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
