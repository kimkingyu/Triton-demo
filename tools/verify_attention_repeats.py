"""离线复核已保存的进程复测数据；不启动 CUDA，不生成新的性能测量。"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
PINNED_PATHS = {
    "kernel_lab/__init__.py", "kernel_lab/_validation.py", "kernel_lab/attention_experiments.py",
    "kernel_lab/attention_reference.py", "kernel_lab/attention_triton.py", "kernel_lab/measurement.py",
    "tools/attention_benchmark.py", "tools/repeat_attention_benchmark.py", "run.sh",
    "requirements.lock.txt", "pyproject.toml",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_file(relative):
    path = (ROOT / relative).resolve()
    check(path.is_relative_to(ROOT.resolve()), "artifact path resolves outside the project")
    return path


def check_close(actual, expected, message):
    check(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15), message)


def check_process_statistics(actual, values):
    expected = {"n_processes": len(values), "median": statistics.median(values) if values else None,
                "min": min(values) if values else None, "max": max(values) if values else None}
    check(actual == expected, "incorrect process-level statistics")


def resolve_source(relative, digest):
    current = local_file(relative)
    if current.is_file() and sha(current) == digest:
        return "current"
    archives = ROOT / "results" / "source_snapshots"
    for folder in sorted(archives.glob("*")):
        candidate = (folder / relative).resolve()
        if candidate.is_relative_to(ROOT.resolve()) and candidate.is_file() and sha(candidate) == digest:
            return "archived"
    raise ValueError(f"Recorded source unavailable or hash differs: {relative}")


def verify(directory):
    directory = directory.resolve()
    check(directory.is_relative_to((ROOT / "results" / "attention_repeats").resolve()) and directory.is_relative_to(ROOT.resolve()), "cohort must stay inside project results/attention_repeats")
    summary, protocol = load(directory / "summary.json"), load(directory / "protocol.json")
    check(summary["completed"] and summary["passed"], "cohort is incomplete or failed")
    check(sha(directory / "protocol.json") == summary["protocol_sha256"], "registered protocol changed")
    repeats = protocol["repeats_per_dtype"]
    check(type(repeats) is int and 2 <= repeats <= 5, "invalid registered repeat count")
    check(len(summary["runs"]) == len(protocol["run_plan"]) == 2 * repeats, "run count mismatch")
    check(len({r["pid"] for r in summary["runs"]}) == len(summary["runs"]), "PID reused")
    check(len({r["process_run_id"] for r in summary["runs"]}) == len(summary["runs"]), "process ID reused")
    check(set(protocol["pinned_files_sha256"]) == PINNED_PATHS, "unexpected pinned source paths")
    source_locations = {name: resolve_source(name, digest) for name, digest in protocol["pinned_files_sha256"].items()}
    settings = protocol["settings"]
    check(settings == {"experiment": "k-stages", "suite": "quick", "rounds": 3, "samples": 20, "inner_repeats": 16, "warmup": 5}, "unexpected measurement settings")
    expected_methods = {"dense_fp32_formula", "sdpa_math", "sdpa_flash", "sdpa_cudnn"} | set(protocol["triton_configurations"])
    check(len(expected_methods) == 8 and len(protocol["fixed_comparisons"]) == 8, "unexpected comparison design")
    observed, inputs = {}, {}
    last_end = None
    row_count = sample_count = measured_count = 0
    for spec, run in zip(protocol["run_plan"], summary["runs"], strict=True):
        check(run["status"] == "validated" and run["returncode"] == 0, "failed process remains in cohort")
        check(all(run[key] == spec[key] for key in ("name", "repeat", "dtype", "order_seed")), "run differs from registered plan")
        start, end = (dt.datetime.fromisoformat(run[key]) for key in ("started_at_utc", "finished_at_utc"))
        check(dt.datetime.fromisoformat(protocol["registered_at_utc"]) <= start <= end, "invalid registration/run timestamps")
        check(last_end is None or last_end <= start, "registered process runs overlap")
        last_end = end
        path = local_file(run["report"])
        check(path.parent == directory / run["name"], "report is not in its isolated run directory")
        check(sha(path) == run["report_sha256"] and sha(path.with_suffix(".csv")) == run["csv_sha256"], "child result changed")
        data = load(path)
        check(data["completed"] and data["passed"], "child result incomplete or failed")
        check(data["process"] == {"pid": run["pid"], "parent_pid": protocol["parent_pid"], "run_id": run["process_run_id"]}, "recorded process identity mismatch")
        check(run["pid"] != protocol["parent_pid"], "measurement reused parent process")
        check(all(data["configuration"][key] == value for key, value in settings.items()), "measurement settings mismatch")
        check(data["configuration"]["dtype"] == spec["dtype"] and data["configuration"]["order_seed"] == spec["order_seed"], "dtype/order seed mismatch")
        check(data["triton_configurations"] == protocol["triton_configurations"], "configuration design drift")
        check(all(protocol["pinned_files_sha256"].get(name) == digest for name, digest in data["source_sha256"].items()), "child source differs from protocol")
        check(all(data[key] == value for key, value in summary["environment"].items()), "environment mismatch")
        with path.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        check(len(csv_rows) == 32 and len(data["cases"]) == 4, "child CSV/case count mismatch")
        fingerprints = []
        for case_index, case in enumerate(data["cases"]):
            expected_n, expected_causal = [(257, False), (257, True), (1024, False), (1024, True)][case_index]
            check(case["shape_BHND"] == [1, 2, expected_n, 64] and case["causal"] == expected_causal and case["seed"] == 1234 + case_index, "workload/input seed mismatch")
            fingerprints.append({key: case[key] for key in ("shape_BHND", "causal", "seed", "strides", "input_sha256")})
            rows = {row["name"]: row for row in case["implementations"]}
            check(len(case["implementations"]) == 8 and set(rows) == expected_methods, "implementation missing or duplicated")
            for name, row in rows.items():
                row_count += 1
                sample_count += len(row["samples"])
                observation = {"median": None, "status": row["status"], "error": row.get("error", "")}
                matches = [entry for entry in csv_rows if int(entry["case"]) == case_index and entry["implementation"] == name]
                check(len(matches) == 1 and matches[0]["status"] == row["status"], "child CSV status mismatch")
                if row["status"] == "measured":
                    measured_count += 1
                    values = sorted(sample["per_call_ms"] for sample in row["samples"])
                    check(len(values) == row["summary"]["sample_count"] == 60, "sample count mismatch")
                    check(len({(s["round"], s["sample_index"]) for s in row["samples"]}) == 60, "duplicate sample indices")
                    for sample in row["samples"]:
                        check(math.isfinite(sample["graph_ms"]) and sample["graph_ms"] > 0 and sample["per_call_ms"] == sample["graph_ms"] / 16, "invalid graph/per-call units")
                        check(case["round_orders"][sample["round"]]["order"][sample["order"]] == name, "sample order mismatch")
                    median = statistics.median(values)
                    position = (len(values) - 1) * 0.95
                    lower, upper = math.floor(position), math.ceil(position)
                    p95 = values[lower] + (position - lower) * (values[upper] - values[lower])
                    for field, value in (("median_ms", median), ("p95_ms", p95), ("min_ms", min(values)), ("max_ms", max(values))):
                        check_close(row["summary"][field], value, f"raw samples do not match {field}")
                    for round_id, value in enumerate(row["round_medians_ms"]):
                        check_close(value, statistics.median(s["per_call_ms"] for s in row["samples"] if s["round"] == round_id), "round median mismatch")
                    for baseline, ratio in row["relative_median_ratios"].items():
                        check_close(ratio, rows[baseline]["summary"]["median_ms"] / median, "child relative ratio mismatch")
                    check_close(float(matches[0]["median_ms"]), median, "child CSV median mismatch")
                    check_close(float(matches[0]["p95_ms"]), p95, "child CSV P95 mismatch")
                    observation["median"] = median
                else:
                    check(not row["required"] and bool(row.get("error")), "required failure or missing unsupported-backend reason")
                key = (run["name"], spec["dtype"], tuple(case["shape_BHND"]), case["causal"], name)
                check(key not in observed, "duplicate process observation")
                observed[key] = observation
            for name, configuration in protocol["triton_configurations"].items():
                check(rows[name]["triton_configuration"] == configuration, "implementation parameters mismatch")
        check(spec["dtype"] not in inputs or inputs[spec["dtype"]] == fingerprints, "input bytes/strides differ within dtype")
        inputs[spec["dtype"]] = fingerprints
    check(row_count == summary["observation_count"] == repeats * 64 and sample_count == summary["raw_sample_count"], "total observation/sample count mismatch")
    check(len(summary["summaries"]) == len(summary["paired_ratios"]) == 64, "summary group count mismatch")
    for row in summary["summaries"]:
        values = []
        for entry in row["process_medians_ms"]:
            observation = observed[(entry["run"], row["dtype"], tuple(row["shape_BHND"]), row["causal"], row["implementation"])]
            check(observation["status"] == "measured" and entry["value"] == observation["median"], "process median mismatch")
            values.append(entry["value"])
        check(row["expected_processes"] == repeats, "expected process count mismatch")
        check_process_statistics(row["statistics_ms"], values)
        for unavailable in row["unavailable"]:
            observation = observed[(unavailable["run"], row["dtype"], tuple(row["shape_BHND"]), row["causal"], row["implementation"])]
            check(unavailable["status"] == observation["status"] and unavailable["error"] == observation["error"], "unavailable reason mismatch")
        check(len(values) + len(row["unavailable"]) == repeats, "process omitted from method summary")
    for row in summary["paired_ratios"]:
        values = []
        for entry in row["process_ratios"]:
            key = (entry["run"], row["dtype"], tuple(row["shape_BHND"]), row["causal"])
            expected = observed[key + (row["baseline"],)]["median"] / observed[key + (row["candidate"],)]["median"]
            check(entry["value"] == expected, "ratio is not paired within one process")
            values.append(expected)
        check(row["expected_processes"] == repeats, "ratio expected-process count mismatch")
        check_process_statistics(row["statistics"], values)
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as handle:
        aggregate_csv = list(csv.DictReader(handle))
    check(len(aggregate_csv) == 64, "aggregate CSV row count mismatch")
    for row, record in zip(summary["summaries"], aggregate_csv, strict=True):
        check(record["dtype"] == row["dtype"] and record["implementation"] == row["implementation"], "aggregate CSV labels mismatch")
        check(int(record["measured_processes"]) == row["statistics_ms"]["n_processes"], "aggregate CSV process count mismatch")
        for field, stat in (("median_of_process_medians_us", "median"), ("min_process_median_us", "min"), ("max_process_median_us", "max")):
            value = row["statistics_ms"][stat]
            check(record[field] == "" if value is None else math.isclose(float(record[field]), value * 1000, rel_tol=1e-12), "aggregate CSV units/value mismatch")
    archive_files = historical_files = 0
    for label in ("attention_query_v1", "attention_k_stages_v1"):
        archive = ROOT / "results" / "source_snapshots" / label
        if not (archive / "manifest.json").is_file():
            continue
        manifest = load(archive / "manifest.json")
        for name, digest in manifest["archived_files_sha256"].items():
            check(sha(archive / name) == digest, f"historical archive changed: {label}/{name}")
            archive_files += 1
            old_query = name.startswith(("results/ir/", "results/attention_ir/", "results/attention_benchmark_fp16_quick.", "results/attention_benchmark_bf16_quick."))
            old_k = label == "attention_k_stages_v1" and name.startswith("results/") and name not in ("results/environment.json", "results/pytest.xml")
            if old_query or old_k:
                check(sha(local_file(name)) == digest, f"historical result changed: {name}")
                historical_files += 1
        for record, sources in manifest["baseline_record_source_hashes"].items():
            for name, digest in sources.items():
                check(sha(archive / name) == digest, f"historical source differs: {record}/{name}")
    return {"scope": "Offline arithmetic/hash audit; not another GPU measurement or a statistical significance test",
            "cohort_id": protocol["cohort_id"], "fresh_processes": 2 * repeats, "registered_workers_serial_timestamps_verified": True,
            "input_bytes_equal_within_dtype": True, "pinned_source_locations": source_locations,
            "benchmark_rows": row_count, "measured_rows": measured_count, "raw_samples": sample_count,
            "method_summary_groups": 64, "paired_ratio_groups": 64, "archived_files_verified": archive_files,
            "historical_result_files_unchanged": historical_files, "auditor_sha256": sha(Path(__file__)), "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path, help="saved cohort directory inside results/attention_repeats")
    args = parser.parse_args()
    try:
        result = verify(args.cohort)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"Verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    destination = args.cohort.resolve() / "verification.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Saved:", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
