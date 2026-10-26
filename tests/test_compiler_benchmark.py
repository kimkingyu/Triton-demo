"""Standard-library-only protocol tests; never launch a performance workload.

Can run without pytest/conftest/GPU via python -m unittest discover -s tests
-p test_compiler_benchmark.py. Fake reports test the same parent audit path.
"""

import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from tools import compiler_benchmark as benchmark


def cases():
    return [{"name": "residual", "dtype": "float32", "dimensions": [2, i + 1]}
            for i in range(10)]


def protocol(repeats=3):
    return benchmark.make_protocol(cases(), repeats, {"source.py": "a" * 64},
                                   cohort_id="test_cohort", parent_pid=100)


def report_for(plan, rep=0, pid=200, factor=1):
    run = plan["runs"][rep]
    report = {"completed": True, "passed": True,
              "process": {"pid": pid, "parent_pid": 100, "uuid": str(pid)},
              "settings": copy.deepcopy(benchmark.SETTINGS), "order_seed": run["order_seed"],
              "source_before": dict(plan["pinned_sha256"]), "source_after": dict(plan["pinned_sha256"]),
              "cases": []}
    for spec in run["cases"]:
        record = {"spec": copy.deepcopy(spec), "input_sha256": ["b" * 64],
                  "input_sha256_after": ["b" * 64], "methods": {}}
        for index, method in enumerate(benchmark.METHODS):
            call_ms = (index + 1) * factor
            raw = [{"round": r, "sample_index": sample, "order": order.index(method),
                    "graph_ms": call_ms * benchmark.SETTINGS["calls_per_replay"], "per_call_ms": call_ms}
                   for r, order in enumerate(spec["round_orders"])
                   for sample in range(benchmark.SETTINGS["samples"])]
            own = method.startswith("fusion_")
            record["methods"][method] = {"status": "measured", "samples": raw,
                "summary": {"median_ms": call_ms},
                "correctness_before": {"passed": True, **benchmark.TOLERANCES[spec["case"]["dtype"]]},
                "correctness_after": {"passed": True},
                "kernel_count": 2 if own else None, "last_host_dispatch_count": 2 if own else None,
                "hot_memory_cache_same_object": True if own else None,
                "artifacts": {"real": "artifact"} if own else None}
        report["cases"].append(record)
    return report


class CompilerBenchmarkProtocolTests(unittest.TestCase):
    def test_defaults_and_fixed_numerical_thresholds(self):
        self.assertEqual(benchmark.SETTINGS, {"rounds": 3, "samples": 20, "calls_per_replay": 16,
                                             "warmup": 5, "replay_warmup": 3})
        self.assertEqual(benchmark.TOLERANCES["float32"], {"rtol": 1e-5, "atol": 1e-6})
        self.assertEqual(benchmark.TOLERANCES["float16"], {"rtol": 2e-3, "atol": 2e-3})
        self.assertEqual(benchmark.TOLERANCES["bfloat16"], {"rtol": 2e-2, "atol": 2e-2})
        self.assertFalse(benchmark.INDUCTOR_OPTIONS["max_autotune"])
        self.assertFalse(benchmark.INDUCTOR_OPTIONS["triton.cudagraphs"])

    def test_protocol_contains_all_predeclared_cases_and_orders(self):
        plan = protocol()
        self.assertEqual(len(plan["runs"]), 3)
        for rep, run in enumerate(plan["runs"]):
            self.assertEqual(run["order_seed"], 4321 + 10000 * rep)
            self.assertEqual(len(run["cases"]), 10)
            for index, spec in enumerate(run["cases"]):
                self.assertEqual(spec["case"], cases()[index])
                self.assertEqual(spec["input_seed"], 2027 + index)
                self.assertEqual(set(spec["preparation_order"]), set(benchmark.METHODS))
                self.assertEqual(len(spec["round_orders"]), 3)
                for order in spec["round_orders"]:
                    self.assertEqual(set(order), set(benchmark.METHODS))
                    self.assertEqual(len(order), 4)

    def test_protocol_order_reproducible_but_not_identical_across_repeats(self):
        first, second = protocol(), protocol()
        self.assertEqual(first["runs"], second["runs"])
        self.assertNotEqual(first["runs"][0]["cases"][0]["round_orders"],
                            first["runs"][1]["cases"][0]["round_orders"])
        self.assertEqual([s["input_seed"] for s in first["runs"][0]["cases"]],
                         [s["input_seed"] for s in first["runs"][1]["cases"]])

    def test_repeat_bounds_and_case_count(self):
        for value in [True, 1, 6, 3.0, "3"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                protocol(value)
        for value in [2, 3, 4, 5]:
            self.assertEqual(len(protocol(value)["runs"]), value)
        with self.assertRaises(ValueError):
            benchmark.make_protocol(cases()[:9], 3, {}, cohort_id="x", parent_pid=1)

    def test_statistics_do_not_pool_raw_samples(self):
        self.assertEqual(benchmark.process_statistics([2, 4, 9]),
                         {"n_processes": 3, "median": 4, "min": 2, "max": 9})
        self.assertEqual(benchmark.process_statistics([])["n_processes"], 0)
        for value in [0, -1, float("nan"), float("inf"), True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                benchmark.process_statistics([value])

    def test_valid_worker_and_cross_process_fingerprints(self):
        plan = protocol()
        first = benchmark.validate_worker(report_for(plan), plan["runs"][0], plan, pid=200)
        second = benchmark.validate_worker(report_for(plan, 1, 201), plan["runs"][1], plan, pid=201)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)

    def test_parent_rejects_report_identity_and_source_drift(self):
        plan = protocol()
        for key, replacement in [("completed", False), ("source_after", {}),
                                 ("order_seed", 1), ("settings", {})]:
            report = report_for(plan)
            report[key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)
        for field in ("pid", "parent_pid", "uuid"):
            report = report_for(plan)
            report["process"][field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_rejects_missing_case_or_changed_input_hash(self):
        plan = protocol()
        for mutate in (lambda r: r["cases"].pop(),
                       lambda r: r["cases"][0].update(input_sha256=["bad"]),
                       lambda r: r["cases"][0].update(input_sha256_after=["c" * 64]),
                       lambda r: r["cases"][0]["spec"].update(input_seed=1234)):
            report = report_for(plan)
            mutate(report)
            with self.assertRaises(ValueError):
                benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_rejects_timing_sample_corruption(self):
        plan = protocol()
        mutations = [lambda row: row["samples"].pop(),
                     lambda row: row["samples"].__setitem__(1, dict(row["samples"][0])),
                     lambda row: row["samples"][0].update(graph_ms=-1),
                     lambda row: row["samples"][0].update(per_call_ms=999),
                     lambda row: row["samples"][0].update(order=(row["samples"][0]["order"] + 1) % 4),
                     lambda row: row["summary"].update(median_ms=10)]
        for mutation in mutations:
            report = report_for(plan)
            mutation(report["cases"][0]["methods"]["eager"])
            with self.assertRaises(ValueError):
                benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_rejects_fake_counts_or_missing_checks_artifacts(self):
        plan = protocol()
        mutations = [("eager", lambda row: row.update(kernel_count=1)),
                     ("eager", lambda row: row.update(correctness_after={})),
                     ("eager", lambda row: row["correctness_before"].update(atol=1)),
                     ("fusion_on", lambda row: row.update(artifacts=None)),
                     ("fusion_off", lambda row: row.update(last_host_dispatch_count=999)),
                     ("fusion_on", lambda row: row.update(hot_memory_cache_same_object=False))]
        for method, mutation in mutations:
            report = report_for(plan)
            mutation(report["cases"][0]["methods"][method])
            with self.assertRaises(ValueError):
                benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_optional_failure_retained_but_required_failure_marks_failed(self):
        plan = protocol()
        report = report_for(plan)
        report["cases"][0]["methods"]["inductor"].update(status="failed", error={"message": "not available"})
        benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)
        summary = benchmark.summarize_reports([report], 3)
        unavailable = next(r for r in summary["methods"] if r["case_index"] == 0 and r["method"] == "inductor")
        self.assertEqual(unavailable["processes"][0]["error"], {"message": "not available"})
        self.assertEqual(unavailable["statistics_ms"]["n_processes"], 0)
        report["cases"][0]["methods"]["fusion_off"].update(status="failed", error={"message": "required failure"})
        report["passed"] = False
        benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)
        report["passed"] = True
        with self.assertRaises(ValueError):
            benchmark.validate_worker(report, plan["runs"][0], plan, pid=200)

    def test_summary_uses_process_medians_and_paired_ratios(self):
        plan = protocol()
        reports = [report_for(plan, i, 200 + i, factor) for i, factor in enumerate((1, 10, 100))]
        # A deliberate within-process difference: median of ratios is not ratio
        # of the aggregated medians. No cross-process sample pooling allowed.
        reports[1]["cases"][0]["methods"]["fusion_off"]["summary"]["median_ms"] = 300
        summary = benchmark.summarize_reports(reports, 3)
        row = next(r for r in summary["methods"] if r["case_index"] == 0 and r["method"] == "fusion_on")
        self.assertEqual(row["statistics_ms"], {"n_processes": 3, "median": 30, "min": 3, "max": 300})
        ratio = next(r for r in summary["paired_ratios"] if r["case_index"] == 0 and r["comparison"] == "fusion_off/fusion_on")
        self.assertEqual([r["value"] for r in ratio["processes"]], [2 / 3, 10, 2 / 3])
        self.assertEqual(ratio["statistics"]["median"], 2 / 3)
        self.assertEqual(summary["expected_processes"], 3)

    def test_source_hash_freeze_detects_changes_additions_removals(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tensor_compiler").mkdir()
            source = root / "tensor_compiler" / "frontend.py"
            source.write_text("v1", encoding="utf-8")
            pinned = benchmark.source_hashes(root)
            benchmark.assert_frozen(pinned, root)
            source.write_text("v2", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "drift"):
                benchmark.assert_frozen(pinned, root)
            source.write_text("v1", encoding="utf-8")
            extra = source.with_name("new.py")
            extra.write_text("new", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                benchmark.assert_frozen(pinned, root)
            extra.unlink()
            source.unlink()
            with self.assertRaises(RuntimeError):
                benchmark.assert_frozen(pinned, root)

    def test_json_writer_retains_all_data_and_rejects_nan(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            benchmark.write_json(path, {"raw": [1, 2, 3], "error": "failed"})
            self.assertEqual(json.loads(path.read_text()), {"raw": [1, 2, 3], "error": "failed"})
            with self.assertRaises(ValueError):
                benchmark.write_json(path, {"bad": float("nan")})
            self.assertEqual(json.loads(path.read_text())["raw"], [1, 2, 3])

    def test_cli_rejects_invalid_parent_or_worker_arguments(self):
        for argv in (["--repeats", "1"], ["--repeats", "6"], ["--worker"], ["--output-dir", "unused"]):
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
                benchmark.main(argv)
            self.assertEqual(caught.exception.code, 2)
        with mock.patch.object(benchmark, "run_parent", return_value=0) as parent:
            self.assertEqual(benchmark.main([]), 0)
            parent.assert_called_once_with(3)
        with mock.patch.object(benchmark, "run_worker", return_value=1) as worker:
            self.assertEqual(benchmark.main(["--worker", "--output-dir", "registered"]), 1)
            worker.assert_called_once_with(Path("registered"))

    def test_parent_launches_serial_fresh_workers_retains_failure_and_protocol(self):
        events = []
        fake_modules = {
            "tensor_compiler.toolchain": types.SimpleNamespace(ensure_tool=lambda: None),
            "tensor_compiler.workloads": types.SimpleNamespace(benchmark_cases=cases),
        }
        class FakeChild:
            def __init__(self, command, **kwargs):
                self.output = Path(command[-1])
                self.index = int(self.output.name.removeprefix("rep")) - 1
                self.pid = 700 + self.index
                self.returncode = None
                events.append(("spawn", self.index))
                self.command, self.environment = command, kwargs["env"]
            def wait(self, timeout=None):
                assert timeout == benchmark.WORKER_TIMEOUT_SECONDS
                events.append(("wait", self.index))
                plan = json.loads((self.output.parent / "protocol.json").read_text())
                report = report_for(plan, self.index, self.pid)
                report["process"]["parent_pid"] = plan["parent_pid"]
                if self.index == 0:
                    report["cases"][0]["methods"]["fusion_off"].update(status="failed", error={"message": "kept failure"})
                    report["passed"] = False
                benchmark.write_json(self.output / "worker.json", report)
                self.returncode = 0 if report["passed"] else 1
                return self.returncode
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            children = []
            def start(command, **kwargs):
                child = FakeChild(command, **kwargs)
                children.append(child)
                return child
            with mock.patch.dict("sys.modules", fake_modules), mock.patch.object(benchmark, "ROOT", root), \
                 mock.patch.object(benchmark, "source_hashes", return_value={"source.py": "a" * 64}), \
                 mock.patch.object(benchmark, "assert_frozen"), mock.patch.object(benchmark.subprocess, "Popen", side_effect=start), \
                 mock.patch("builtins.print"):
                self.assertEqual(benchmark.run_parent(3), 1)
            self.assertEqual(events, [("spawn", 0), ("wait", 0), ("spawn", 1), ("wait", 1), ("spawn", 2), ("wait", 2)])
            cohorts = list((root / "results" / "compiler_benchmark").iterdir())
            self.assertEqual(len(cohorts), 1)
            cohort = cohorts[0]
            registered = json.loads((cohort / "protocol.json").read_text())
            self.assertTrue(all(run["status"] == "pending" for run in registered["runs"]))
            execution = json.loads((cohort / "execution.json").read_text())
            self.assertEqual([run["status"] for run in execution["runs"]], ["required_method_failed", "passed", "passed"])
            summary = json.loads((cohort / "summary.json").read_text())
            self.assertEqual(summary["valid_reports"], 3)
            self.assertFalse(summary["passed"])
            for child in children:
                self.assertEqual(child.command[0], benchmark.sys.executable)
                self.assertIn("--worker", child.command)
                self.assertEqual(child.environment["TRITON_CACHE_DIR"], str(child.output / "triton_cache"))
                self.assertEqual(child.environment["TORCHINDUCTOR_CACHE_DIR"], str(child.output / "inductor_cache"))
                self.assertTrue((child.output / "stdout.log").exists())
                self.assertTrue((child.output / "stderr.log").exists())

    def test_parent_refuses_measurement_after_source_drift_without_retry(self):
        fake_modules = {
            "tensor_compiler.toolchain": types.SimpleNamespace(ensure_tool=lambda: None),
            "tensor_compiler.workloads": types.SimpleNamespace(benchmark_cases=cases),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.dict("sys.modules", fake_modules), mock.patch.object(benchmark, "ROOT", root), \
                 mock.patch.object(benchmark, "source_hashes", return_value={"source.py": "a" * 64}), \
                 mock.patch.object(benchmark, "assert_frozen", side_effect=RuntimeError("source drift")), \
                 mock.patch.object(benchmark.subprocess, "Popen") as launch, mock.patch("builtins.print"):
                self.assertEqual(benchmark.run_parent(3), 1)
                launch.assert_not_called()
            cohort = next((root / "results" / "compiler_benchmark").iterdir())
            execution = json.loads((cohort / "execution.json").read_text())
            self.assertTrue(all(run["status"] == "not_started_source_drift" for run in execution["runs"]))
            self.assertEqual(json.loads((cohort / "summary.json").read_text())["valid_reports"], 0)


if __name__ == "__main__":
    unittest.main()
