"""Restricted CPU fixtures test consistency only, never GPU timing evidence.

Run independently of the repository GPU conftest with:
    python tests/test_deepening_protocol.py
"""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import deepening_protocol as protocol
from tools import deepening_audit as audit


def numeric(dtype):
    return {"passed": True, **protocol.NUMERIC_TOLERANCES[dtype], "max_absolute_error": 0.0}


def measurement(orders, *, same=False, ratio=1.0, shape=None, dtype="fp16"):
    """Invented CPU arithmetic fixture, explicitly not a device observation."""
    paired = protocol.paired_module()
    settings = dict(paired.DEFAULT_SETTINGS)
    import math
    shape = shape or [1]
    capture = {"device": "cuda:0", "stream": 7, "output_device": "cuda:0", "output_shape": shape,
               "output_dtype": "torch.float16" if dtype == "fp16" else "torch.bfloat16", "output_numel": math.prod(shape), "output_data_ptr": 101,
               "output_is_cuda": True, "calls_per_replay": 16, "graph_alias_of": None}
    captures = {"A": dict(capture), "B": {**capture, "output_data_ptr": 101 if same else 202,
                                          "graph_alias_of": "A" if same else None}}
    calibrations = {label: {"alias_of": None, "replays": 1, "pilots": [
        {"label": label, "event_ms": 8.0, "replays": 1, "step": step} for step in (0, 1)]} for label in "AB"}
    if same:
        calibrations["B"] = {"alias_of": "A", "replays": 1, "pilots": []}
    warmups = []
    for phase, block, label in [("initial", None, label) for label in "AB"] + [("refresh", block, label) for block in range(10) for label in "AB"]:
        target = settings["initial_warmup_ms" if phase == "initial" else "refresh_warmup_ms"]
        warmups.append({"phase": phase, "block": block, "label": label, "target_ms": target,
                        "elapsed_ms": target, "windows": [{"label": label, "event_ms": target, "replays": 1}]})
    samples = []
    for block, order in enumerate(orders):
        for position, label in enumerate(order):
            event_ms = 8.0 * ratio if label == "A" else 8.0
            samples.append({"label": label, "block": block, "position": position, "event_ms": event_ms,
                            "replays": 1, "calls_per_replay": 16, "per_call_ms": event_ms / 16})
    value = {"schema_version": 1, "protocol": "default", "settings": settings,
             "limits": dict(paired.LIMITS), "orders": list(orders), "captures": captures,
             "calibration": calibrations, "warmup": warmups, "samples": samples,
             "execution_valid": True, "failure": None, "wall_elapsed_s": 1.0}
    value["summary"] = paired.summarize_pair(value)
    paired.validate_measurement(value)
    return value


class Fixture:
    def __init__(self, root, mode="stability", *, quality=True, gate=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        frozen = self.root / "source_snapshot"
        self.pinned = {}
        for name in protocol.REQUIRED_SOURCES:
            content = ("fixture compiler" if name.endswith("tcg-opt") else "# restricted CPU fixture\n").encode()
            path = frozen / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            self.pinned[name] = protocol.digest(path)
        packages = {name: {"available": False, "reason": "restricted fixture"} for name in protocol.DEPENDENCIES}
        for name in ("torch", "triton", "tilelang", "tvm-ffi"):
            packages[name] = {"available": True, "version": "fixture", "metadata": {
                "METADATA": {"available": False}, "RECORD": {"available": False}}}
        optimizer = protocol.file_info(frozen / ".build/tensor_compiler/tcg-opt")
        dependencies = {"schema_version": 1, "scope": protocol.FINGERPRINT_SCOPE,
            "python": {"sha256": "d" * 64}, "packages": packages,
            "locks": {name: {"sha256": self.pinned[name]} for name in ("requirements.lock.txt", "requirements.tilelang.lock.txt")},
            "binaries": {"fixture-optimizer": optimizer},
            "compiler_categories": {name: {"available": name == "optimizer", "paths": ["fixture-optimizer"] if name == "optimizer" else []}
                for name in ("optimizer", "nvcc", "ptxas", "cicc", "libdevice", "libtriton", "libtilelang", "tvmffi")}}
        self.protocol = protocol.make_protocol(mode, "base", self.pinned, dependencies,
            cohort_id=self.root.name, parent={"pid": 10, "uuid": "parent", "python": sys.executable, "boot_id": "fixture-boot"}, gate_ref=gate)
        self.reports = [self.report(run, quality=quality) for run in (1, 2, 3)]
        self.save()

    def artifact(self, run, case, spec):
        directory = self.root / "artifacts" / str(run) / case["id"] / spec["id"].replace(":", "_")
        directory.mkdir(parents=True, exist_ok=True)
        def saved(name, content):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return protocol.file_info(path)
        identity = {"backend_target": spec["backend"], "backend_options": spec["backend_options"], "fusion": True,
                    "gemm_policy_version": "shape-v1", "optimizer_sha256": self.pinned[".build/tensor_compiler/tcg-opt"],
                    "python_source_sha256": protocol.canonical_hash({}), "cpp_source_sha256": protocol.canonical_hash({}),
                    "torch": "fixture", "triton": "fixture", "backend_versions": {}, "graph": {"fixture": True}}
        identity["python_source_sha256"], identity["cpp_source_sha256"] = audit._source_identity(self.root)
        decisions = []
        if case["op"] != "rmsnorm":
            shape = case["shape"]
            dimensions = [(shape[0], shape[2], shape[1])] if case["op"] == "gemm" else [(shape[0], shape[2], shape[1]), (shape[0], shape[2], shape[1]), (shape[0], shape[1], shape[2])]
            for index, (m, n, k) in enumerate(dimensions):
                effective = spec["config"]
                if effective == "shape":
                    effective = "legacy" if m < 64 or n < 64 or k < 32 or k % 32 or n % 32 else "wide" if n >= 256 and k >= 256 else "balanced"
                bm, bn, bk = {"legacy": (32, 32, 32), "balanced": (64, 64, 32), "wide": (64, 128, 32), "deep": (64, 64, 64)}[effective]
                decisions.append({"node_id": f"mm{index}", "unit_id": f"u{index}", "M": m, "N": n, "K": k,
                    "requested_preset": spec["config"], "effective_preset": effective, "BM": bm, "BN": bn, "BK": bk,
                    "num_warps": 4, "threads": 128, "num_stages": 2, "policy_version": "shape-v1", "reason": "restricted fixture"})
        compilation = {"identity": identity, "cache_key": protocol.canonical_hash(identity),
                       "gemm_plan": {"policy_version": "shape-v1", "decisions": decisions}}
        units, scheduled = [], []
        for index, decision in enumerate(decisions or [None]):
            identifier = f"u{index}"
            backend = spec["backend"]
            source = f"import {backend}\n"
            options, grid = {"num_stages": 1}, [1]
            if decision:
                import math
                bm, bn, bk = (decision[k] for k in ("BM", "BN", "BK"))
                grid = [math.ceil(decision["M"] / bm), math.ceil(decision["N"] / bn)]
                options = {k: decision[k] for k in ("BM", "BN", "BK", "num_stages", "num_warps", "threads")}
                if backend == "triton":
                    source += f'def fixture_kernel():\n    row = tl.program_id(0) * BM\n    column = tl.program_id(1) * BN\n    reduction = tl.arange(0, BK)\n    acc = tl.zeros((BM, BN), tl.float32)\n    for block in range(tl.cdiv({decision["K"]}, BK)):\n        kk = block * BK\n'
                else:
                    source += f'def fixture_kernel():\n    with T.Kernel({grid[0]}, {grid[1]}, threads=128) as (bx, by):\n        a = T.alloc_shared(({bm}, {bk}), "float16")\n        b = T.alloc_shared(({bk}, {bn}), "float16")\n        acc = T.alloc_fragment(({bm}, {bn}), "float32")\n        for block in T.Pipelined({math.ceil(decision["K"] / bk)}, num_stages=2):\n            row = bx * {bm}\n            column = by * {bn}\n            kk = block * {bk}\n'
            units.append({"id": identifier, "kind": "gemm" if decision else "rms_norm", "backend_target": backend,
                          "grid": grid, "options": options, "gemm_decision": decision,
                          "files": {"source": saved(identifier + ".py", source)}})
            scheduled.append({"id": identifier, "kind": units[-1]["kind"], "nodes": [f"n{index}"], "domain_shape": [1]})
        return compilation, {"compilation": compilation, "backend_target": spec["backend"], "backend_options": spec["backend_options"],
            "kernel_count": len(units), "units": units, "compiler_ir_files": {
                "graph.json": saved("graph.json", json.dumps(identity["graph"])),
                "ir/schedule.json": saved("schedule.json", json.dumps({"units": scheduled})),
                "ir/optimized.mlir": saved("optimized.mlir", "// no fusion region required\n")}}

    def report(self, run, quality=True):
        value = {"schema_version": 3, "cohort_id": self.protocol["cohort_id"], "run": run,
            "process": {"pid": 100 + run, "ppid": 10, "uuid": f"worker{run}", "python": sys.executable, "boot_id": "fixture-boot"},
            "source_before": self.pinned, "source_after": self.pinned,
            "dependencies_before": self.protocol["dependencies"], "dependencies_after": self.protocol["dependencies"],
            "telemetry_before": {"available": False}, "telemetry_after": {"available": False},
            "precision": dict(protocol.PRECISION), "completed": True, "execution_passed": True, "quality_passed": quality, "cases": []}
        by_id = {c["id"]: c for c in self.protocol["cases"]}
        paired = protocol.paired_module()
        for identifier in self.protocol["expected_groups"][str(run)]["case_order"]:
            spec = by_id[identifier]
            row = {"spec": spec, "input_sha256": ["e" * 64], "input_sha256_after": ["e" * 64],
                   "input_metadata": [{"shape": spec["shape"], "dtype": spec["dtype"]}], "methods": {}, "controls": {}, "comparisons": {}}
            for method_id, method_spec in spec["methods"].items():
                method = {"spec": method_spec, "status": "passed", "numeric_before": numeric(spec["dtype"]),
                          "numeric_after": numeric(spec["dtype"]), "prepare_and_first_execution_seconds": 0.1,
                          "captured_numeric_before": numeric(spec["dtype"]), "captured_numeric_after": numeric(spec["dtype"]),
                          "independent_numeric_before": numeric(spec["dtype"]), "independent_numeric_after": numeric(spec["dtype"]),
                          "capture_batch": {"policy": copy.deepcopy(protocol.CAPTURE_POLICY), "target_ms": 4.0,
                              "attempts": [{"calls_per_graph": 16, "single_replay_ms": [8.0, 8.0]}],
                              "calls_per_graph": 16, "status": "target_met", "single_graph_floor_passed": True}}
                if method_spec["backend"] in protocol.BACKENDS:
                    method["compilation"], method["artifacts"] = self.artifact(run, spec, method_spec)
                row["methods"][method_id] = method
            for group_id, group_spec in spec["controls"].items():
                same = group_spec["kind"] == "same_graph"
                measured = measurement(self.protocol["expected_groups"][str(run)]["orders"][group_id], same=same, ratio=1.0 if quality else 1.2,
                    shape=spec["shape"][:2] if spec["op"] != "gemm" else [spec["shape"][0], spec["shape"][2]], dtype=spec["dtype"])
                signature = protocol.source_signature(row["methods"][group_spec["method_id"]]["artifacts"])
                row["controls"][group_id] = {"id": group_id, "spec": group_spec, "measurement": measured,
                    "statistics": measured["summary"], "execution_passed": True, "status": "passed" if quality else "unstable",
                    "quality": paired.control_quality(measured), "capture_identity": {"a": "graphA", "b": "graphA" if same else "graphB"},
                    "source_signature_a": signature, "source_signature_b": signature}
            for group_id, group_spec in spec["comparisons"].items():
                measured = measurement(self.protocol["expected_groups"][str(run)]["orders"][group_id], ratio=2.0,
                    shape=spec["shape"][:2] if spec["op"] != "gemm" else [spec["shape"][0], spec["shape"][2]], dtype=spec["dtype"])
                row["comparisons"][group_id] = {"id": group_id, "spec": group_spec, "measurement": measured,
                    "statistics": measured["summary"], "execution_passed": True, "correctness_passed": True,
                    "quality_passed": quality, "performance_claim_allowed": quality, "control_ids": group_spec["control_ids"],
                    "status": "passed" if quality else "unstable"}
            value["cases"].append(row)
        return value

    def save(self):
        def dump(name, value):
            (self.root / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
        dump("protocol.json", self.protocol)
        dump("dependency_snapshot.json", self.protocol["dependencies"])
        for report in self.reports:
            dump(f'worker_{report["run"]}.json', report)
        summary = protocol.summarize_reports(self.reports, self.protocol)
        summary["reports"] = [f'worker_{r["run"]}.json' for r in self.reports]
        dump("summary.json", summary)
        dump("execution.json", {"schema_version": 3, "cohort_id": self.protocol["cohort_id"], "parent": self.protocol["parent"], "completed": True,
            "runs": [{"run": r["run"], "pid": r["process"]["pid"], "returncode": 0 if r["quality_passed"] else 2 if r["execution_passed"] else 1,
                "status": "passed" if r["quality_passed"] else "unstable" if r["execution_passed"] else "failed", "started_at_utc": f'2026-01-01T00:00:{r["run"] * 2:02d}+00:00',
                "finished_at_utc": f'2026-01-01T00:00:{r["run"] * 2 + 1:02d}+00:00', "budget_seconds": 1,
                "command": [sys.executable, "fixture-only"]} for r in self.reports]})
        return summary


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fixture = Fixture(Path(self.temp.name) / "base")

    def test_complete_restricted_fixture_audits(self):
        result = audit.audit_cohort(self.fixture.root)
        self.assertTrue(result["integrity_passed"])
        self.assertTrue(result["quality_passed"])
        self.assertEqual(result["worker_count"], 3)
        self.assertEqual(result["counts"]["controls"], 48)
        self.assertFalse(any(g["performance_claim_allowed"] for g in result["groups"]))

    def test_fixed_cases_methods_orders_and_budgets(self):
        cases = protocol.fixed_cases("schedule")
        self.assertEqual(len(cases), 10)
        self.assertEqual(len(cases[-1]["methods"]), 6)
        self.assertEqual(len(cases[0]["methods"]), 10)
        self.assertEqual(self.fixture.protocol["budgets"], {"total_seconds": 900, "worker_seconds": 300})
        self.assertNotEqual(self.fixture.protocol["expected_groups"]["1"], self.fixture.protocol["expected_groups"]["2"])
        for spec in self.fixture.protocol["cases"]:
            self.assertEqual(spec["input_seed"], next(c for c in protocol.fixed_cases("stability") if c["id"] == spec["id"])["input_seed"])

    def test_normalization_tamper_rejected(self):
        report = copy.deepcopy(self.fixture.reports[0])
        group = next(iter(report["cases"][0]["controls"].values()))
        group["measurement"]["samples"][0]["per_call_ms"] *= 16
        with self.assertRaises(ValueError):
            protocol.validate_worker(report, 1, self.fixture.protocol)

    def test_sampling_order_and_case_order_tamper_rejected(self):
        for case_order in (False, True):
            report = copy.deepcopy(self.fixture.reports[0])
            if case_order:
                report["cases"].reverse()
            else:
                group = next(iter(report["cases"][0]["controls"].values()))
                group["measurement"]["samples"][0]["label"] = "Z"
            with self.assertRaises(ValueError):
                protocol.validate_worker(report, 1, self.fixture.protocol)

    def test_summary_quality_tamper_rejected(self):
        saved = audit.load(self.fixture.root / "summary.json")
        saved["quality_passed"] = False
        (self.fixture.root / "summary.json").write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "summary drift"):
            audit.audit_cohort(self.fixture.root)

    def test_missing_worker_cannot_be_complete_pass(self):
        summary = protocol.summarize_reports(self.fixture.reports[:2], self.fixture.protocol)
        self.assertFalse(summary["completed"])
        self.assertFalse(summary["quality_passed"])
        self.assertEqual(summary["groups"][0]["statistics"]["n_processes"], 2)

    def test_cross_backend_label_rejected(self):
        report = copy.deepcopy(self.fixture.reports[0])
        method = next(iter(report["cases"][0]["methods"].values()))
        method["spec"]["backend"] = "other"
        with self.assertRaises(ValueError):
            protocol.validate_worker(report, 1, self.fixture.protocol)

    def test_same_and_separate_capture_provenance_rejected(self):
        report = copy.deepcopy(self.fixture.reports[0])
        group = next(iter(report["cases"][0]["controls"].values()))
        group["capture_identity"]["b"] = "not-the-same"
        with self.assertRaisesRegex(ValueError, "graph identity"):
            protocol.validate_worker(report, 1, self.fixture.protocol)

    def test_input_and_numerical_tolerance_tamper_rejected(self):
        for kind in ("hash", "tolerance", "nan"):
            report = copy.deepcopy(self.fixture.reports[0])
            if kind == "hash":
                report["cases"][0]["input_sha256_after"] = ["f" * 64]
            else:
                numeric_row = next(iter(report["cases"][0]["methods"].values()))["numeric_after"]
                numeric_row["rtol" if kind == "tolerance" else "max_absolute_error"] = 100 if kind == "tolerance" else float("nan")
            with self.assertRaises(ValueError):
                protocol.validate_worker(report, 1, self.fixture.protocol)

    def test_snapshot_and_artifact_corruption_rejected(self):
        for kind in ("snapshot", "artifact"):
            path = self.fixture.root / "source_snapshot" / "kernel_lab/measurement.py" if kind == "snapshot" else next(iter(self.fixture.reports[0]["cases"][0]["methods"].values()))["artifacts"]["units"][0]["files"]["source"]["path"]
            path = Path(path)
            original = path.read_bytes()
            path.write_bytes(original + b"\n# corruption")
            with self.assertRaises(ValueError):
                audit.audit_cohort(self.fixture.root)
            path.write_bytes(original)

    def test_unstable_is_preserved_not_quality_true(self):
        fixture = Fixture(Path(self.temp.name) / "unstable", quality=False)
        result = audit.audit_cohort(fixture.root)
        self.assertTrue(result["integrity_passed"])
        self.assertTrue(result["execution_passed"])
        self.assertFalse(result["quality_passed"])
        self.assertEqual(result["groups"][0]["statistics"]["median_ratio"], 1.2)

    def test_schedule_rejects_nonpassing_gate_and_fake_tile(self):
        failed = Fixture(Path(self.temp.name) / "failed", quality=False)
        reference = {"path": str(failed.root / "summary.json"), "sha256": protocol.digest(failed.root / "summary.json"), "cohort_id": failed.protocol["cohort_id"]}
        schedule = Fixture(Path(self.temp.name) / "schedule", mode="schedule", gate=reference)
        # Frozen dependency paths deliberately bind this fixture's own source;
        # use identical inventory to exercise quality rather than path mismatch.
        schedule.protocol["dependencies"] = copy.deepcopy(failed.protocol["dependencies"])
        for report in schedule.reports:
            report["dependencies_before"] = report["dependencies_after"] = schedule.protocol["dependencies"]
        schedule.save()
        with self.assertRaisesRegex(ValueError, "not a complete passing stability"):
            audit.verify_reference(schedule.root, reference, schedule.protocol, "gate")
        report = copy.deepcopy(schedule.reports[0])
        method = next(iter(report["cases"][0]["methods"].values()))
        method["compilation"]["gemm_plan"]["decisions"][0]["BM"] = 999
        with self.assertRaisesRegex(ValueError, "tile/config"):
            protocol.validate_worker(report, 1, schedule.protocol)

    def test_real_ab_ratio_not_forced_near_one(self):
        reference = {"path": "not-read-by-protocol.json", "sha256": "f" * 64, "cohort_id": "passing-stability"}
        schedule = Fixture(Path(self.temp.name) / "ratios", mode="schedule", gate=reference)
        result = protocol.summarize_reports(schedule.reports, schedule.protocol)
        comparisons = [g for g in result["groups"] if g["kind"] == "comparisons"]
        self.assertTrue(all(g["statistics"]["median_ratio"] == 2.0 and g["performance_claim_allowed"] for g in comparisons))

    def test_spawn_pid_and_overlap_rejected(self):
        original = audit.load(self.fixture.root / "execution.json")
        for kind in ("pid", "overlap"):
            value = copy.deepcopy(original)
            if kind == "pid":
                value["runs"][0]["pid"] = 999
            else:
                value["runs"][1]["started_at_utc"] = value["runs"][0]["started_at_utc"]
            (self.fixture.root / "execution.json").write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                audit.audit_cohort(self.fixture.root)

    def test_partial_measurement_kept_as_execution_failure(self):
        report = copy.deepcopy(self.fixture.reports[0])
        group = next(iter(report["cases"][0]["controls"].values()))
        group["measurement"]["execution_valid"] = False
        group["measurement"]["failure"] = {"message": "calibration budget"}
        group["measurement"]["samples"] = group["measurement"]["samples"][:2]
        group.update(statistics=None, execution_passed=False, quality={"quality_passed": False}, error={"message": "budget"})
        report.update(completed=False, execution_passed=False, quality_passed=False)
        state = protocol.validate_worker(report, 1, self.fixture.protocol)
        self.assertTrue(state["integrity_passed"])
        self.assertFalse(state["execution_passed"])

    def test_full_schedule_gate_and_actual_launch_artifacts(self):
        reference = {"path": str(self.fixture.root / "summary.json"), "sha256": protocol.digest(self.fixture.root / "summary.json"), "cohort_id": self.fixture.protocol["cohort_id"]}
        schedule = Fixture(Path(self.temp.name) / "valid-schedule", mode="schedule", gate=reference)
        schedule.protocol["dependencies"] = copy.deepcopy(self.fixture.protocol["dependencies"])
        for report in schedule.reports:
            report["dependencies_before"] = report["dependencies_after"] = schedule.protocol["dependencies"]
        schedule.save()
        self.assertTrue(audit.audit_cohort(schedule.root)["quality_passed"])
        method = next(iter(schedule.reports[0]["cases"][0]["methods"].values()))
        method["artifacts"]["units"][0]["options"]["BM"] = 999
        schedule.save()
        with self.assertRaisesRegex(ValueError, "actual GEMM launch"):
            audit.audit_cohort(schedule.root)

    def test_snapshot_creation_checks_source_and_path(self):
        root = self.fixture.root / "source_snapshot"
        pinned = protocol.source_hashes(root)
        destination = Path(self.temp.name) / "copy"
        protocol.snapshot_sources(destination, pinned, root=root)
        self.assertEqual(protocol.source_hashes(destination), pinned)
        with self.assertRaisesRegex(ValueError, "initially be empty"):
            protocol.snapshot_sources(destination, pinned, root=root)
        with self.assertRaises(ValueError):
            protocol.snapshot_sources(Path(self.temp.name) / "escape", {"../outside": "e" * 64}, root=root)

    def test_dependency_metadata_uses_actual_bytes_not_record_claim(self):
        directory = Path(self.temp.name) / "distribution"
        directory.mkdir()
        for name, content in (("demo.dist-info/METADATA", "Version: 1\n"),
                              ("demo.dist-info/RECORD", "unrelated.py,sha256=fake,99\n"),
                              ("unrelated.py", "must not be content hashed"), ("libtriton.so", "compiler-binary")):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        class Distribution:
            version = "1.0"
            files = [Path(name) for name in ("demo.dist-info/METADATA", "demo.dist-info/RECORD", "unrelated.py", "libtriton.so")]
            def locate_file(self, entry):
                return directory / entry
        with mock.patch.object(protocol.importlib.metadata, "distribution", return_value=Distribution()):
            package, binaries = protocol._distribution("demo")
        self.assertEqual(package["metadata"]["RECORD"]["sha256"], protocol.digest(directory / "demo.dist-info/RECORD"))
        self.assertEqual(binaries, [(directory / "libtriton.so").resolve()])
        self.assertNotIn("unrelated.py", str(package))

    def test_extended_only_accepts_matching_quality_failed_base(self):
        failed = Fixture(Path(self.temp.name) / "base-failure", quality=False)
        reference = {"path": str(failed.root / "summary.json"), "sha256": protocol.digest(failed.root / "summary.json"), "cohort_id": failed.protocol["cohort_id"]}
        extended = protocol.make_protocol("stability", "extended", failed.pinned, failed.protocol["dependencies"],
            cohort_id="extended", parent=failed.protocol["parent"], previous_ref=reference)
        self.assertEqual(extended["settings"], protocol.paired_module().EXTENDED_SETTINGS)
        self.assertFalse(audit.verify_reference(self.fixture.root, reference, extended, "previous")["quality_passed"])
        passing = {"path": str(self.fixture.root / "summary.json"), "sha256": protocol.digest(self.fixture.root / "summary.json"), "cohort_id": self.fixture.protocol["cohort_id"]}
        extended["dependencies"] = self.fixture.protocol["dependencies"]
        with self.assertRaisesRegex(ValueError, "only follow"):
            audit.verify_reference(self.fixture.root, passing, extended, "previous")
        with self.assertRaises(ValueError):
            protocol.make_protocol("stability", "extended", failed.pinned, failed.protocol["dependencies"], cohort_id="bad", parent=failed.protocol["parent"])

    def test_captured_numeric_failure_blocks_comparison_claim(self):
        reference = {"path": "not-loaded", "sha256": "f" * 64, "cohort_id": "gate"}
        fixture = Fixture(Path(self.temp.name) / "numeric", mode="schedule", gate=reference)
        report = copy.deepcopy(fixture.reports[0])
        row = report["cases"][0]
        method_id = next(iter(row["methods"]))
        row["methods"][method_id]["captured_numeric_after"] = {"passed": False}
        report["execution_passed"] = report["quality_passed"] = False
        with self.assertRaisesRegex(ValueError, "correctness flag"):
            protocol.validate_worker(report, 1, fixture.protocol)
        for comparison in row["comparisons"].values():
            if method_id in (comparison["spec"]["a"], comparison["spec"]["b"]):
                comparison.update(correctness_passed=False, performance_claim_allowed=False, status="failed")
        self.assertFalse(protocol.validate_worker(report, 1, fixture.protocol)["execution_passed"])

    def test_process_level_not_pooled_block_aggregation(self):
        reports = copy.deepcopy(self.fixture.reports)
        group_id = next(iter(reports[0]["cases"][0]["controls"]))
        for report, ratio in zip(reports, (1.0, 1.2, 1.4)):
            case = next(row for row in report["cases"] if group_id in row["controls"])
            group = case["controls"][group_id]
            measured = group["measurement"]
            for sample in measured["samples"]:
                if sample["label"] == "A":
                    sample["event_ms"] *= ratio
                    sample["per_call_ms"] *= ratio
            measured["summary"] = protocol.paired_module().summarize_pair(measured)
            group["statistics"] = measured["summary"]
            group["quality"] = protocol.paired_module().control_quality(measured)
            report["quality_passed"] = ratio == 1.0
        result = protocol.summarize_reports(reports, self.fixture.protocol)
        group = next(g for g in result["groups"] if g["group_id"] == group_id)
        self.assertEqual(group["statistics"]["aggregation_unit"], "process")
        self.assertEqual(group["statistics"]["median_ratio"], 1.2)
        self.assertFalse(result["quality_passed"])

    def test_capture_batch_selection_limits_and_positive_pilots(self):
        batch = copy.deepcopy(next(iter(self.fixture.reports[0]["cases"][0]["methods"].values()))["capture_batch"])
        protocol.validate_capture_batch(batch, self.fixture.protocol)
        for mutation in ("skip", "negative", "nan", "continue", "early_stop", "wrong_selected", "wrong_status", "missing"):
            invalid = copy.deepcopy(batch)
            if mutation == "skip":
                invalid["attempts"][0]["calls_per_graph"] = 64
            elif mutation == "negative":
                invalid["attempts"][0]["single_replay_ms"][0] = 0.0
            elif mutation == "nan":
                invalid["attempts"][0]["single_replay_ms"][1] = float("nan")
            elif mutation == "continue":
                invalid["attempts"].append({"calls_per_graph": 64, "single_replay_ms": [8.0, 8.0]})
            elif mutation == "early_stop":
                invalid["attempts"][0]["single_replay_ms"] = [1.0, 1.0]
            elif mutation == "wrong_selected":
                invalid["calls_per_graph"] = 64
            elif mutation == "wrong_status":
                invalid["status"] = "max_calls"
            else:
                invalid["attempts"] = []
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                protocol.validate_capture_batch(invalid, self.fixture.protocol)
        maximum = {**batch, "attempts": [{"calls_per_graph": count, "single_replay_ms": [1.0, 1.0]}
            for count in protocol.CAPTURE_POLICY["choices"]], "calls_per_graph": 4096, "status": "max_calls"}
        protocol.validate_capture_batch(maximum, self.fixture.protocol)
        maximum["attempts"][-1]["single_replay_ms"] = [0.49, 1.0]
        with self.assertRaisesRegex(ValueError, "duration floor"):
            protocol.validate_capture_batch(maximum, self.fixture.protocol)

    def test_capture_batch_denominator_and_partial_behavior(self):
        report = copy.deepcopy(self.fixture.reports[0])
        method = next(iter(report["cases"][0]["methods"].values()))
        method["capture_batch"]["calls_per_graph"] = 64
        method["capture_batch"]["attempts"] = [{"calls_per_graph": 16, "single_replay_ms": [1.0, 1.0]},
            {"calls_per_graph": 64, "single_replay_ms": [8.0, 8.0]}]
        with self.assertRaisesRegex(ValueError, "denominator"):
            protocol.validate_worker(report, 1, self.fixture.protocol)
        partial = {"policy": protocol.CAPTURE_POLICY, "target_ms": 4.0,
                   "attempts": [{"calls_per_graph": 16, "single_replay_ms": [1.0]}]}
        protocol.validate_capture_batch(partial, self.fixture.protocol, complete=False)
        with self.assertRaises(ValueError):
            protocol.validate_capture_batch(partial, self.fixture.protocol)
        result = protocol.summarize_reports(self.fixture.reports, self.fixture.protocol)
        self.assertEqual(result["counts"]["capture_pilot_windows"], result["counts"]["methods"] * 2)

    def test_plain_cpu_import_does_not_import_gpu_packages(self):
        script = "import sys; from tools import deepening_protocol as p; p._settings('base'); assert not any(k in sys.modules for k in ('torch','triton','tilelang','numpy'))"
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
