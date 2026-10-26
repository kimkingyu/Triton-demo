"""Synthetic schema2 integrity fixtures, NEVER evidence of GPU performance.

All tests are stdlib-only and can also run with unittest without CUDA/pytest.
"""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from tools import compiler_benchmark as legacy
from tools import compiler_audit
from tools import dual_backend_benchmark as benchmark
from tools import dual_backend_audit as audit

SMALL = {"rounds": 1, "samples": 2, "calls_per_replay": 2, "warmup": 1,
         "replay_warmup": 0, "event_samples": 2, "host_samples": 2}


def dependencies():
    return {"python": {"path": "/synthetic/python", "sha256": "a" * 64},
        "packages": {name: {"available": True, "version": "synthetic-1", "files": {"/synthetic/" + name: "a" * 64}}
                     for name in benchmark.DEPENDENCIES}}


def protocol(suite="dual-stages"):
    return benchmark.make_protocol({"fake.py": "a" * 64}, dependencies(),
        cohort_id="SYNTHETIC_NOT_GPU", parent_pid=100, suite=suite, settings=SMALL)


def stat_record(plan):
    deps = plan["dependencies"]
    metadata = {name: p["version"] if p["available"] else None for name, p in deps["packages"].items()}
    paths = {deps["python"]["path"]}
    for package in deps["packages"].values():
        paths.update(package.get("files", {}))
    return {"file_count": len(paths), "stat_sha256": "a" * 64,
        "metadata_sha256": hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest(), "changed_stat_content_rechecks": 0}


def report_for(plan, run_index=0, factor=1):
    run = plan["runs"][run_index]
    result = {"schema_version": 2, "completed": True, "passed": True,
        "process": {"pid": 200 + run_index, "parent_pid": 100, "uuid": f"{200 + run_index:032x}"},
        "settings": copy.deepcopy(plan["settings"]), "order_seed": run["order_seed"],
        "source_before": copy.deepcopy(plan["pinned_sha256"]), "source_after": copy.deepcopy(plan["pinned_sha256"]),
        "dependencies_before": copy.deepcopy(plan["dependencies"]), "dependencies_after": copy.deepcopy(plan["dependencies"]),
        "precision": dict(benchmark.PRECISION), "dependency_stat_before": stat_record(plan), "dependency_stat_after": stat_record(plan),
        "cases": [], "environment": {"device": "SYNTHETIC, NOT A GPU MEASUREMENT"}}
    for spec in run["cases"]:
        count = {"matmul": 3, "mlp": 5, "ffn": 5, "rms_norm": 2, "swiglu": 2}[spec["case"]["name"]]
        record = {"spec": copy.deepcopy(spec), "input_sha256": ["b" * 64] * count,
            "input_sha256_after": ["b" * 64] * count, "numerical_gate_passed": True, "methods": {},
            "dependency_stat_before": stat_record(plan), "dependency_stat_after": stat_record(plan)}
        result["cases"].append(record)
        for i, (method, options) in enumerate(spec["methods"].items()):
            ms = (i + 1) * factor
            samples = {}
            for metric in benchmark.METRICS:
                n = plan["settings"][{"graph": "samples", "events": "event_samples", "host": "host_samples"}[metric]]
                samples[metric] = [{"per_call_ms": ms, "round": r, "sample_index": j, "order": order.index(method),
                    **({"graph_ms": ms * plan["settings"]["calls_per_replay"]} if metric == "graph" else {})}
                    for r, order in enumerate(spec["round_orders"]) for j in range(n)]
            own = options["backend_target"] is not None
            row = {"options": copy.deepcopy(options), "status": "measured", "samples": samples,
                "summary": {metric: benchmark.sample_summary([s["per_call_ms"] for s in raw]) for metric, raw in samples.items()},
                "kernel_count": 1 if own else None, "last_host_dispatch_count": 1 if own else None,
                "cold_compile_and_first_execution_wall_seconds": .01,
                "pytorch_allocator": {"baseline_allocated_bytes": 100, "max_allocated_bytes": 120, "incremental_peak_bytes": 20}}
            for key in ("correctness_before", "correctness_after", "post_uncaptured_correctness"):
                row[key] = {"passed": True, **plan["tolerances"][spec["case"]["dtype"]]}
            if own:
                row.update(hot_memory_cache_same_object=True, hot_memory_cache_lookup_wall_seconds=.0001,
                    logical_materialized_bytes=1024,
                    compilation={"backend_target": options["backend_target"], "backend_options": options["backend_options"], "eager_fallback": False},
                    artifacts={"backend_target": options["backend_target"], "backend_options": options["backend_options"],
                        "units": [{"backend_target": options["backend_target"], "files": {"source": {"sha256": "c" * 64}}}]})
            record["methods"][method] = row
    return result


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def save_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode())
    return {"path": str(path), "sha256": benchmark.digest(path), "bytes": path.stat().st_size}


def fixture(cohort):
    """Build explicit fake artifacts solely to exercise offline validation."""
    frozen = cohort / "source_snapshot"
    names = ("tools/compiler_benchmark.py", "tools/compiler_audit.py", "tools/dual_backend_benchmark.py",
        "tools/dual_backend_audit.py", "kernel_lab/measurement.py", "tensor_compiler/compiler.py", "compiler/fake.cpp",
        ".build/tensor_compiler/tcg-opt")
    for name in names:
        save_file(frozen / name, "SYNTHETIC NOT EXECUTABLE GPU EVIDENCE\n")
    pinned = {name: benchmark.digest(frozen / name) for name in names}
    plan = benchmark.make_protocol(pinned, dependencies(), cohort_id="SYNTHETIC_NOT_GPU", parent_pid=100,
                                   suite="dual-stages", settings=SMALL)
    write(cohort / "protocol.json", plan)
    write(cohort / "dependency_snapshot.json", plan["dependencies"])
    pyhash, cpphash = hashlib.sha256(), hashlib.sha256()
    pyhash.update(b"compiler.py")
    pyhash.update((frozen / "tensor_compiler/compiler.py").read_bytes())
    cpphash.update(b"compiler/fake.cpp")
    cpphash.update((frozen / "compiler/fake.cpp").read_bytes())
    reports, executions = [], []
    for index, registered in enumerate(plan["runs"]):
        report = report_for(plan, index)
        reports.append(report)
        for case in report["cases"]:
            for method, row in case["methods"].items():
                opts = row["options"]
                target = opts["backend_target"]
                if not target:
                    continue
                directory = cohort / registered["name"] / "artifacts" / str(case["spec"]["index"]) / method
                cache = cohort / registered["name"] / "cache" / str(case["spec"]["index"]) / method
                identity = {"backend_target": target, "backend_options": opts["backend_options"], "fusion": opts["fusion"],
                    "optimizer_sha256": pinned[".build/tensor_compiler/tcg-opt"], "python_source_sha256": pyhash.hexdigest(),
                    "cpp_source_sha256": cpphash.hexdigest(), "backend_versions": {target: "synthetic-1"},
                    "torch": "synthetic-1", "triton": "synthetic-1", "graph": {"SYNTHETIC": True}}
                key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
                schedule_data = {"units": [{"id": "u0", "kind": "matmul", "domain_shape": [2, 2],
                    "nodes": ["v0", "v1"] if opts["fusion"] else ["v0"]}]}
                schedule = save_file(cache / "ir/schedule.json", json.dumps(schedule_data))
                write(cache / "cache_manifest.json", {"identity": identity, "schedule_sha256": schedule["sha256"]})
                compilation = {**row["compilation"], "identity": identity, "cache_key": key,
                    "disk_artifact_reused": False, "artifact_directory": str(cache)}
                row["compilation"] = compilation
                optimized = ('%0 = "tcg.fusion"(%arg0) ({\n'
                    '  %1 = "tcg.matmul"(%arg0) {id = "v0"}\n'
                    '  %2 = "tcg.relu"(%1) {id = "v1"}\n'
                    '  "tcg.yield"(%2)\n'
                    '}) {domain_shape = array<i64: 2, 2>, kind = "matmul"}\n'
                    if opts["fusion"] else 'module { %0 = "tcg.matmul"(%arg0) {id = "v0"} }')
                ir = {"graph.json": save_file(directory / "compiler_ir/graph.json", json.dumps(identity["graph"])),
                    "ir/schedule.json": save_file(directory / "compiler_ir/ir/schedule.json", json.dumps(schedule_data)),
                    "ir/optimized.mlir": save_file(directory / "compiler_ir/ir/optimized.mlir", optimized)}
                files = {"source": save_file(directory / "u0/generated.py", "import " + target + "\n# SYNTHETIC TEST ONLY\n")}
                for stage in (("ttir", "ttgir", "llir", "ptx", "cubin") if target == "triton" else ("cuda", "tilelang_ir")):
                    files[stage] = save_file(directory / "u0" / ("kernel." + stage), "SYNTHETIC TEST ARTIFACT")
                unit = {"id": "u0", "kind": "matmul", "backend_target": target, "files": files,
                    "options": dict(opts["backend_options"]), "resources": {"n_regs_driver_reported": 8,
                        "execution_backend": "tvm_ffi", "target": "cuda", "tilelang_version": "synthetic-1"},
                    "resource_scope": "SYNTHETIC TEST FIXTURE, NOT GPU RESOURCES"}
                artifacts = {"backend_target": target, "backend_options": opts["backend_options"], "compilation": compilation,
                    "kernel_count": 1, "last_host_dispatch_count": 1, "logical_materialized_bytes": 1024,
                    "units": [unit], "compiler_ir_files": ir}
                row["artifacts"] = artifacts
                write(directory / "compiled_artifacts.json", artifacts)
        write(cohort / registered["name"] / "worker.json", report)
        executions.append({**copy.deepcopy(registered), "pid": report["process"]["pid"], "status": "passed", "returncode": 0})
    summary = {"passed": True, **benchmark.summarize_reports(reports)}
    write(cohort / "execution.json", {"completed": True, "passed": True, "runs": executions})
    write(cohort / "summary.json", summary)
    benchmark.write_csv(cohort / "summary.csv", plan, summary)
    return plan


class DualProtocolTests(unittest.TestCase):
    def test_fixed_matrix_and_dtype_processes(self):
        plan = protocol("dual")
        benchmark.validate_protocol(plan)
        self.assertEqual(len(plan["runs"]), 6)
        self.assertEqual([r["dtype"] for r in plan["runs"]].count("float16"), 3)
        for dtype in benchmark.DTYPES:
            cases = benchmark.fixed_cases(dtype)
            self.assertEqual(len(cases), 19)
            self.assertEqual(len([c for c in cases if c["name"] == "matmul"]), 6)
            self.assertEqual(len([c for c in cases if c["name"] == "ffn"]), 6)
            self.assertIn({"name": "matmul", "dtype": dtype, "dimensions": [37, 257, 193]}, cases)
        self.assertEqual(plan["tolerances"], {d: legacy.TOLERANCES[d] for d in benchmark.DTYPES})

    def test_reproducible_order_and_identical_input_seeds(self):
        a, b = protocol(), protocol()
        self.assertEqual(a["runs"], b["runs"])
        self.assertNotEqual(a["runs"][0]["cases"][0]["preparation_order"], a["runs"][1]["cases"][0]["preparation_order"])
        self.assertEqual([c["input_seed"] for c in a["runs"][0]["cases"]], [c["input_seed"] for c in a["runs"][1]["cases"]])

    def test_stages_same_budget_both_backends_and_splits(self):
        plan = protocol()
        for run in plan["runs"]:
            self.assertEqual([c["case"]["split"] for c in run["cases"]], ["training", "heldout"])
            for spec in run["cases"]:
                self.assertEqual(len(spec["methods"]), 8)
                for backend in ("triton", "tilelang"):
                    self.assertEqual(spec["methods"][backend + "_on_s1"]["backend_options"], {"num_stages": 1})
                    self.assertEqual(spec["methods"][backend + "_on"]["backend_options"], {"num_stages": 2})

    def test_protocol_rejects_changes(self):
        for mutation in (lambda p: p["precision"].update(allow_tf32=True), lambda p: p["runs"].pop(),
                         lambda p: p["runs"][0]["cases"][0]["methods"]["triton_on"].update(backend_options={"num_stages": 3}),
                         lambda p: p["tolerances"]["float16"].update(atol=.1)):
            plan = copy.deepcopy(protocol())
            mutation(plan)
            with self.assertRaises(ValueError):
                benchmark.validate_protocol(plan)
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                benchmark.make_protocol({}, {}, cohort_id="x", parent_pid=1, settings={**SMALL, "samples": value})

    def test_valid_worker_and_medians_not_pooled(self):
        plan = protocol()
        reports = [report_for(plan, i, v) for i, v in enumerate((1, 10, 100))]
        fingerprints = [benchmark.validate_worker(r, plan["runs"][i], plan, pid=200 + i) for i, r in enumerate(reports)]
        self.assertEqual(fingerprints[0], fingerprints[1])
        summary = benchmark.summarize_reports(reports)
        row = next(r for r in summary["methods"] if r["method"] == "eager" and r["case_index"] == 0 and r["metric"] == "graph")
        self.assertEqual(row["statistics_ms"], {"n_processes": 3, "median": 10, "min": 1, "max": 100})
        ratio = next(r for r in summary["paired_ratios"] if r["comparison"] == "eager/triton_on" and r["case_index"] == 0 and r["metric"] == "graph")
        self.assertEqual(ratio["statistics"]["median"], .25)

    def test_reject_worker_identity_options_and_input_mutation(self):
        plan = protocol()
        mutations = (lambda r: r["process"].update(pid=100), lambda r: r["process"].update(uuid="bad"),
            lambda r: r.update(source_after={}), lambda r: r.update(dependencies_after={}),
            lambda r: r["precision"].update(allow_tf32=True), lambda r: r["cases"].pop(),
            lambda r: r["cases"][0].update(input_sha256_after=["d" * 64] * 3),
            lambda r: r["cases"][0]["methods"]["triton_on"]["options"].update(cache=False),
            lambda r: r["cases"][0]["methods"]["triton_on"]["artifacts"]["units"][0].update(backend_target="tilelang"))
        for mutation in mutations:
            report = report_for(plan)
            mutation(report)
            with self.assertRaises(ValueError):
                benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_reject_raw_samples_all_timing_scopes(self):
        plan = protocol()
        for metric in benchmark.METRICS:
            for mutation in (lambda row: row["samples"][metric].pop(),
                             lambda row: row["samples"][metric][0].update(per_call_ms=-1),
                             lambda row: row["samples"][metric][0].update(order=999),
                             lambda row: row["summary"][metric].update(p95_ms=99)):
                report = report_for(plan)
                mutation(report["cases"][0]["methods"]["eager"])
                with self.assertRaises(ValueError):
                    benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_gate_no_measurement_when_required_check_fails(self):
        plan = protocol()
        report = report_for(plan)
        record = report["cases"][0]
        record["numerical_gate_passed"] = False
        for name, row in record["methods"].items():
            row.update(status="blocked", error={"message": "numerical gate"}, samples={m: [] for m in benchmark.METRICS})
        record["methods"]["tilelang_on"].pop("correctness_before")
        report["passed"] = False
        benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)
        record["methods"]["eager"]["samples"]["host"] = [{"round": 0, "sample_index": 0,
            "order": record["spec"]["round_orders"][0].index("eager"), "per_call_ms": 1}]
        with self.assertRaises(ValueError):
            benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_failed_partial_raw_is_not_a_validation_escape(self):
        plan = protocol()
        report = report_for(plan)
        row = report["cases"][0]["methods"]["triton_on"]
        row.update(status="failed", error={"message": "synthetic failure"})
        report["passed"] = False
        benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)
        row["samples"]["graph"][0]["per_call_ms"] = float("nan")
        with self.assertRaises(ValueError):
            benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_dependency_inventory_includes_transitive_runtime_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            parent = folder / "root.py"
            child = folder / "runtime.so"
            parent.write_bytes(b"synthetic source")
            child.write_bytes(b"synthetic binary")
            packages = {
                "rootpkg": types.SimpleNamespace(version="1", files=[parent], locate_file=lambda p: p,
                    requires=["childpkg>=2", 'ignored-extra; extra == "dev"']),
                "childpkg": types.SimpleNamespace(version="2", files=[child], locate_file=lambda p: p,
                    requires=["rootpkg>=1"])}
            def distribution(name):
                if name not in packages:
                    raise benchmark.importlib.metadata.PackageNotFoundError(name)
                return packages[name]
            with mock.patch.object(benchmark, "DEPENDENCIES", ("rootpkg",)), mock.patch.object(
                    benchmark.importlib.metadata, "distribution", side_effect=distribution):
                inventory = benchmark.dependency_hashes()
            self.assertEqual(set(inventory["packages"]), {"rootpkg", "childpkg"})
            self.assertEqual(inventory["packages"]["childpkg"]["files"][str(child.resolve())], benchmark.digest(child))

    def test_explicit_cuda_seeds_cover_locked_installed_distributions(self):
        required = {"nvidia-cuda-crt", "nvidia-nvvm", "nvidia-cuda-nvrtc", "nvidia-cuda-runtime",
            "nvidia-cublas", "nvidia-cusolver", "nvidia-cusparse", "nvidia-cufft", "nvidia-cudnn-cu13",
            "nvidia-nvjitlink", "nvidia-curand"}
        self.assertTrue(required.issubset(benchmark.CUDA_DEPENDENCIES))
        lock = Path(__file__).resolve().parents[1] / "requirements.tilelang.lock.txt"
        if lock.is_file():
            locked = {line.split("==", 1)[0] for line in lock.read_text(encoding="utf-8").splitlines()
                      if line.startswith(("cuda-", "nvidia-")) and "==" in line}
            self.assertTrue(locked.issubset(benchmark.CUDA_DEPENDENCIES), locked - set(benchmark.CUDA_DEPENDENCIES))

    def test_installed_metadata_inventory_keys_without_hashing_large_packages(self):
        # Real environment distribution metadata/versions, but substitute one
        # tiny file per distribution. This tests inventory membership only,
        # NEVER substitutes mock file hashes in a measurement cohort.
        original = benchmark.importlib.metadata.distribution
        tiny = Path(__file__).resolve()
        def metadata_only(name):
            actual = original(name)
            return types.SimpleNamespace(version=actual.version, requires=actual.requires,
                                         files=[tiny], locate_file=lambda p: p)
        with mock.patch.object(benchmark.importlib.metadata, "distribution", side_effect=metadata_only):
            inventory = benchmark.dependency_hashes()
        self.assertTrue(set(benchmark.CUDA_DEPENDENCIES).issubset(inventory["packages"]))
        for name in benchmark.CUDA_DEPENDENCIES:
            try:
                installed = original(name)
            except benchmark.importlib.metadata.PackageNotFoundError:
                self.assertEqual(inventory["packages"][name], {"available": False})
            else:
                self.assertTrue(inventory["packages"][name]["available"])
                self.assertEqual(inventory["packages"][name]["version"], installed.version)
                self.assertEqual(set(inventory["packages"][name]["files"]), {str(tiny)})

    def test_dependency_stat_change_forces_content_recheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dependency.bin"
            path.write_bytes(b"first")
            expected = {"python": {"path": str(path), "sha256": benchmark.digest(path)}, "packages": {}}
            first, record = benchmark.dependency_stat_check(expected)
            self.assertEqual(record["changed_stat_content_rechecks"], 0)
            with mock.patch.object(benchmark, "digest", wraps=benchmark.digest) as content:
                benchmark.dependency_stat_check(expected, first)
                content.assert_not_called()
            path.touch()
            # Force a distinct stamp even on coarse timestamp filesystems.
            changed = {k: tuple(v[:-1]) + (-1,) for k, v in first.items()}
            with mock.patch.object(benchmark, "digest", wraps=benchmark.digest) as content:
                _, record = benchmark.dependency_stat_check(expected, changed)
                content.assert_called_once_with(str(path))
                self.assertEqual(record["changed_stat_content_rechecks"], 1)
            path.write_bytes(b"tampered bytes")
            with self.assertRaises(ValueError):
                benchmark.dependency_stat_check(expected, first)

    def test_optional_liger_failure_retained_with_fixed_contract(self):
        plan = protocol("dual")
        report = report_for(plan)
        for record in report["cases"]:
            if "liger" in record["methods"]:
                row = record["methods"]["liger"]
                row.update(status="unavailable", error={"message": "synthetic absent optional package"}, samples={m: [] for m in benchmark.METRICS})
                if record["spec"]["case"]["name"] == "rms_norm":
                    self.assertEqual(row["options"]["forward_options"]["casting_mode"], "gemma")
                    self.assertFalse(row["options"]["forward_options"]["in_place"])
        benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)
        summary = benchmark.summarize_reports([report])
        liger = [r for r in summary["methods"] if r["method"] == "liger"]
        self.assertTrue(liger)
        self.assertTrue(all(r["statistics_ms"]["n_processes"] == 0 for r in liger))

    def test_legacy_entry_routes_without_running_gpu(self):
        with mock.patch.object(benchmark, "main", return_value=17) as run:
            self.assertEqual(legacy.main(["--suite", "dual"]), 17)
            run.assert_called_once_with(["--suite", "dual"])
        with mock.patch.object(legacy, "run_parent", return_value=18):
            self.assertEqual(legacy.main([]), 18)
        with mock.patch.object(audit, "verify", return_value={"passed": True}) as verify, tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(compiler_audit.main(["--suite", "dual", tmp]), 0)
            verify.assert_called_once_with(Path(tmp), suite="dual")


class DualOfflineAuditTests(unittest.TestCase):
    def test_single_op_rms_norm_on_off_artifacts_allow_zero_fusion_regions(self):
        with tempfile.TemporaryDirectory() as tmp:
            cohort = Path(tmp)
            plan = fixture(cohort)
            # Artifact-level synthetic RMSNorm fixture, not claimed as a
            # measurement or a replacement for the fixed GEMM workload suite.
            report = audit.load(cohort / "float16_rep01/worker.json")
            for backend in ("triton", "tilelang"):
                for mode in ("off", "on"):
                    row = report["cases"][0]["methods"][backend + "_" + mode]
                    artifacts = row["artifacts"]
                    schedule = {"units": [{"id": "u0", "kind": "rms_norm", "nodes": ["v0"], "domain_shape": [2, 2]}]}
                    cache = Path(row["compilation"]["artifact_directory"])
                    saved = save_file(cache / "ir/schedule.json", json.dumps(schedule))
                    manifest = audit.load(cache / "cache_manifest.json")
                    manifest["schedule_sha256"] = saved["sha256"]
                    write(cache / "cache_manifest.json", manifest)
                    for name, content in (("ir/schedule.json", json.dumps(schedule)),
                            ("ir/optimized.mlir", 'module { %0 = "tcg.rms_norm"(%arg0, %arg1) {id = "v0"} }')):
                        path = Path(artifacts["compiler_ir_files"][name]["path"])
                        artifacts["compiler_ir_files"][name] = save_file(path, content)
                    artifacts["units"][0]["kind"] = "rms_norm"
                    export = Path(artifacts["units"][0]["files"]["source"]["path"]).parent.parent / "compiled_artifacts.json"
                    write(export, artifacts)
                    self.assertGreater(audit.verify_artifacts(cohort, row, row["options"], plan), 0)

    def test_fusion_schedule_rejects_fake_region_or_wrong_nodes_kind_domain(self):
        off = {"units": [{"id": "u0", "kind": "rms_norm", "nodes": ["v0"], "domain_shape": [2, 2]}]}
        unfused_ir = 'module { %0 = "tcg.rms_norm"(%a, %w) {id = "v0"} }'
        for enabled in (False, True):
            audit.verify_fusion_schedule(unfused_ir, off, enabled)
        fused = {"units": [{"id": "u0", "kind": "pointwise", "nodes": ["v0", "v1"], "domain_shape": [2, 2]}]}
        fused_ir = ('%0 = "tcg.fusion"(%a) ({\n'
            '%1 = "tcg.add"(%a) {id = "v0"}\n'
            '%2 = "tcg.relu"(%1) {id = "v1"}\n'
            '"tcg.yield"(%2)\n'
            '}) {domain_shape = array<i64: 2, 2>, kind = "pointwise"}')
        audit.verify_fusion_schedule(fused_ir, fused, True)
        for ir, schedule, enabled in ((fused_ir, fused, False), (fused_ir, off, True),
                (unfused_ir, fused, True), (fused_ir.replace('id = "v1"', 'id = "v9"'), fused, True),
                (fused_ir.replace('kind = "pointwise"', 'kind = "row"'), fused, True),
                (fused_ir.replace('i64: 2, 2', 'i64: 2, 3'), fused, True)):
            with self.assertRaises(ValueError):
                audit.verify_fusion_schedule(ir, schedule, enabled)

    def test_cuda_compiler_strong_dependency_edges_are_retained(self):
        # Synthetic strong-edge graph only, not a claim about installed torch's
        # cuda-toolkit extras. Required backend-version packages must also be
        # explicitly seeded if they are only reachable via unactivated extras.
        edges = {"nvidia-cuda-nvcc": ["nvidia-cuda-crt", "nvidia-nvvm"],
                 "torch": ["nvidia-cublas"], "nvidia-cublas": ["nvidia-cuda-nvrtc"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.bin"
            path.write_bytes(b"synthetic-only")
            def distribution(name):
                return types.SimpleNamespace(version="13.0.88", files=[path], locate_file=lambda p: p,
                                             requires=edges.get(name, []))
            with mock.patch.object(benchmark.importlib.metadata, "distribution", side_effect=distribution):
                inventory = benchmark.dependency_hashes()
            for name in ("nvidia-cuda-crt", "nvidia-nvvm", "nvidia-cuda-nvrtc"):
                self.assertIn(name, inventory["packages"])

    def test_valid_frozen_fixture_survives_current_tree_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            cohort = Path(tmp)
            fixture(cohort)
            with mock.patch.object(benchmark, "source_hashes", side_effect=AssertionError("must not read current tree")):
                result = audit.verify(cohort)
            self.assertTrue(result["passed"])
            self.assertEqual(result["valid_processes"], 6)
            self.assertGreater(result["raw_samples_verified"], 0)
            self.assertGreater(result["artifact_files_verified"], 0)

    def test_tampered_missing_worker_csv_source_and_cross_backend_rejected(self):
        def change_worker(cohort, mutate):
            path = cohort / "float16_rep01/worker.json"
            report = audit.load(path)
            mutate(report)
            write(path, report)
        mutations = (
            lambda c: (c / "float16_rep01/worker.json").unlink(),
            lambda c: save_file(c / "summary.csv", "tampered"),
            lambda c: save_file(c / "source_snapshot/tools/dual_backend_benchmark.py", "changed"),
            lambda c: change_worker(c, lambda r: r["cases"][0]["methods"]["eager"]["samples"]["graph"][0].update(per_call_ms=999)),
            lambda c: change_worker(c, lambda r: r["cases"][0]["methods"]["tilelang_on"]["artifacts"]["units"][0].update(backend_target="triton")),
            lambda c: change_worker(c, lambda r: r["process"].update(uuid=f"{201:032x}")),
            lambda c: change_worker(c, lambda r: r["cases"][0]["methods"]["triton_on"]["compilation"]["identity"].update(fusion=False)),
            lambda c: save_file(c / "float16_rep01/artifacts/0/tilelang_on/u0/generated.py", "import triton\n"),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate), tempfile.TemporaryDirectory() as tmp:
                cohort = Path(tmp)
                fixture(cohort)
                mutate(cohort)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    audit.verify(cohort)

    def test_summary_worker_loss_and_ratio_forgery_rejected(self):
        for mutate in (lambda s: s["methods"].pop(), lambda s: s["paired_ratios"][0]["processes"][0].update(value=42)):
            with tempfile.TemporaryDirectory() as tmp:
                cohort = Path(tmp)
                fixture(cohort)
                path = cohort / "summary.json"
                summary = audit.load(path)
                mutate(summary)
                write(path, summary)
                with self.assertRaises(ValueError):
                    audit.verify(cohort)


if __name__ == "__main__":
    unittest.main()
