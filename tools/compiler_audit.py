"""离线核验编译器消融与真实编译产物；不启动 GPU，也不生成新性能测量。"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compiler_benchmark import METHODS, SETTINGS, assert_frozen, validate_worker


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(cohort):
    cohort = cohort.resolve()
    check(cohort.is_relative_to((ROOT / "results" / "compiler_benchmark").resolve()), "cohort outside project benchmark directory")
    protocol, execution, summary = (load(cohort / name) for name in ("protocol.json", "execution.json", "summary.json"))
    check(execution["completed"] and execution["passed"] and summary["passed"], "cohort incomplete or failed")
    assert_frozen(protocol["pinned_sha256"])
    check(len(execution["runs"]) == protocol["repeats"] == summary["valid_reports"], "process count mismatch")
    reports, fingerprints, environment = {}, None, None
    rows = raw = compiled_files = ir_files = 0
    patterns = {"residual": (3, 1), "softmax": (5, 1), "matmul": (3, 1), "mlp": (6, 2)}
    for run in execution["runs"]:
        check(run["status"] == "passed" and run["returncode"] == 0, "failed registered process")
        report = load(cohort / run["name"] / "worker.json")
        original = next(item for item in protocol["runs"] if item["name"] == run["name"])
        current = validate_worker(report, original, protocol, pid=run["pid"])
        check(fingerprints is None or current == fingerprints, "input bytes differ across processes")
        fingerprints = current
        env = {key: value for key, value in report["environment"].items() if key != "cache_paths"}
        check(environment is None or env == environment, "environment drift")
        environment = env
        reports[run["pid"]] = report
        for case in report["cases"]:
            expected_off, expected_on = patterns[case["spec"]["case"]["name"]]
            for method, row in case["methods"].items():
                rows += 1
                if row["status"] != "measured":
                    check(method == "inductor" and bool(row.get("error")), "required method failed")
                    continue
                values = sorted(sample["per_call_ms"] for sample in row["samples"])
                raw += len(values)
                check(len(values) == 60 and row["post_uncaptured_correctness"]["passed"], "missing actual post-execution verification")
                position = (len(values) - 1) * 0.95
                low, high = math.floor(position), math.ceil(position)
                p95 = values[low] + (position - low) * (values[high] - values[low])
                for key, expected in (("median_ms", statistics.median(values)), ("p95_ms", p95), ("min_ms", min(values)), ("max_ms", max(values))):
                    check(math.isclose(row["summary"][key], expected, rel_tol=1e-12, abs_tol=1e-15), "raw sample summary mismatch")
                if method not in ("fusion_off", "fusion_on"):
                    continue
                expected = expected_off if method == "fusion_off" else expected_on
                check(row["kernel_count"] == row["last_host_dispatch_count"] == expected, "actual compiler dispatch count mismatch")
                check(row["compilation"]["eager_fallback"] is False, "unexpected fallback")
                artifact = row["artifacts"]
                check(len(artifact["units"]) == expected, "compiled unit count mismatch")
                for relative, info in artifact["compiler_ir_files"].items():
                    check(sha(Path(info["path"])) == info["sha256"], "compiler IR artifact changed")
                    ir_files += 1
                for unit in artifact["units"]:
                    check(unit["files"]["cubin"]["bytes"] > 0 and unit["resources"]["n_regs_driver_reported"] > 0, "no actual CUDA compilation artifact")
                    for info in unit["files"].values():
                        check(sha(Path(info["path"])) == info["sha256"], "compiled source/IR/CUBIN artifact changed")
                        compiled_files += 1
                final_ir = Path(artifact["compiler_ir_files"]["ir/optimized.mlir"]["path"]).read_text(encoding="utf-8")
                check(('"tcg.fusion"' in final_ir) == (method == "fusion_on"), "recorded fusion mode does not match actual MLIR")
    check(len(reports) == protocol["repeats"], "PID reused")
    check(len({report["process"]["uuid"] for report in reports.values()}) == len(reports), "UUID reused")
    for row in summary["methods"]:
        values = []
        for process in row["processes"]:
            record = reports[process["pid"]]["cases"][row["case_index"]]["methods"][row["method"]]
            check(process["status"] == record["status"], "summary discarded method failure")
            if process["status"] == "measured":
                check(process["median_ms"] == record["summary"]["median_ms"], "process median mismatch")
                values.append(process["median_ms"])
        check_statistics(row["statistics_ms"], values)
    for row in summary["paired_ratios"]:
        values = []
        baseline = row["comparison"].split("/")[0]
        for process in row["processes"]:
            case = reports[process["pid"]]["cases"][row["case_index"]]
            expected = case["methods"][baseline]["summary"]["median_ms"] / case["methods"]["fusion_on"]["summary"]["median_ms"]
            check(process["value"] == expected, "ratio not paired inside a process")
            values.append(expected)
        check_statistics(row["statistics"], values)
    with (cohort / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["case", "workload", "dtype", "dimensions", "method", "processes", "median_of_process_medians_us", "min_process_median_us", "max_process_median_us"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summary["methods"]:
            case = protocol["runs"][0]["cases"][row["case_index"]]["case"]
            stats = row["statistics_ms"]
            writer.writerow({"case": row["case_index"], "workload": case["name"], "dtype": case["dtype"], "dimensions": "x".join(map(str, case["dimensions"])),
                             "method": row["method"], "processes": stats["n_processes"],
                             "median_of_process_medians_us": None if stats["median"] is None else stats["median"] * 1000,
                             "min_process_median_us": None if stats["min"] is None else stats["min"] * 1000,
                             "max_process_median_us": None if stats["max"] is None else stats["max"] * 1000})
    xml = ET.parse(ROOT / "results/pytest.xml").getroot()
    suites = [xml] if xml.tag == "testsuite" else xml.findall(".//testsuite")
    counts = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
    check(not any(counts[key] for key in ("failures", "errors", "skipped")), "regression not clean")
    origin = ET.parse(ROOT / "results/source_snapshots/compiler_origin_v1/results/pytest.xml").getroot()
    old_ids = {(node.get("classname"), node.get("name")) for node in origin.findall(".//testcase")}
    new_ids = {(node.get("classname"), node.get("name")) for node in xml.findall(".//testcase")}
    check(old_ids.issubset(new_ids), "original regression cases were removed")
    return {"scope": "Offline arithmetic/compiled-artifact audit, not another GPU measurement or hardware counter collection",
            "cohort_id": protocol["cohort_id"], "valid_processes": len(reports), "method_rows": rows, "raw_samples": raw,
            "compiled_files_verified": compiled_files, "compiler_ir_files_verified": ir_files,
            "method_groups": len(summary["methods"]), "paired_ratio_groups": len(summary["paired_ratios"]),
            "input_bytes_equal": True, "original_regression_cases_preserved": len(old_ids), "junit_counts_including_subtests": counts,
            "auditor_sha256": sha(Path(__file__)), "passed": True}


def check_statistics(actual, values):
    expected = {"n_processes": len(values), "median": statistics.median(values) if values else None,
                "min": min(values) if values else None, "max": max(values) if values else None}
    check(actual == expected, "incorrect process-level statistics")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("legacy", "dual", "dual-stages"), default="legacy")
    parser.add_argument("cohort", type=Path)
    args = parser.parse_args(argv)
    if args.suite != "legacy":
        from tools.dual_backend_audit import verify as verify_dual
        result = verify_dual(args.cohort, suite=args.suite)
    else:
        result = verify(args.cohort)
    (args.cohort / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
