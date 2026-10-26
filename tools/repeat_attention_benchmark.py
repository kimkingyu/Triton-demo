"""串行启动独立进程复测固定四组合；按进程汇总，不合并样本冒充独立实验。"""

import argparse
from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kernel_lab.attention_experiments import K_STAGE_PAIRS, get_attention_configs


SETTINGS = {"experiment": "k-stages", "suite": "quick", "rounds": 3, "samples": 20, "inner_repeats": 16, "warmup": 5}
PINNED_PATHS = (
    "kernel_lab/__init__.py", "kernel_lab/_validation.py", "kernel_lab/attention_experiments.py",
    "kernel_lab/attention_reference.py", "kernel_lab/attention_triton.py", "kernel_lab/measurement.py",
    "tools/attention_benchmark.py", "tools/repeat_attention_benchmark.py", "run.sh",
    "requirements.lock.txt", "pyproject.toml",
)
METHODS = ("dense_fp32_formula", "sdpa_math", "sdpa_flash", "sdpa_cudnn") + tuple(c.name for c in get_attention_configs("k-stages"))
PAIRS = tuple((name, first, second) for name, first, second, _ in K_STAGE_PAIRS) + (
    ("A_over_D", "triton_q32_k32_s1", "triton_q32_k64_s2"),
    ("Flash_over_D", "sdpa_flash", "triton_q32_k64_s2"),
    ("Math_over_D", "sdpa_math", "triton_q32_k64_s2"),
    ("cuDNN_over_D", "sdpa_cudnn", "triton_q32_k64_s2"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hashes():
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in PINNED_PATHS}


def make_run_plan(repeats):
    require(type(repeats) is int and 2 <= repeats <= 5, "repeats must be an integer in 2..5")
    return [
        {"name": f"rep{rep + 1:02d}_{dtype}", "repeat": rep + 1, "dtype": dtype,
         "order_seed": 4321 + 10000 * rep, "status": "pending"}
        for rep in range(repeats) for dtype in ("float16", "bfloat16")
    ]


def process_statistics(values):
    """输入是一进程一个值，不是进程内的 60 个重放样本。"""
    if not values:
        return {"n_processes": 0, "median": None, "min": None, "max": None}
    require(all(math.isfinite(value) and value > 0 for value in values), "process values must be finite and positive")
    return {"n_processes": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def validate_report(data, spec, pid, pinned):
    require(data.get("completed") and data.get("passed"), "child report is incomplete or required methods failed")
    require(data["process"]["pid"] == pid and data["process"]["parent_pid"] == os.getpid(), "child/parent PID mismatch")
    require(bool(data["process"]["run_id"]), "missing process run ID")
    configuration = data["configuration"]
    require(all(configuration.get(key) == value for key, value in SETTINGS.items()), "measurement settings drifted")
    require(configuration["dtype"] == spec["dtype"] and configuration["order_seed"] == spec["order_seed"], "dtype/order seed mismatch")
    require(data["triton_configurations"] == {c.name: c.parameters() for c in get_attention_configs("k-stages")}, "fixed configurations drifted")
    require(len(data["source_sha256"]) == 5 and all(pinned.get(path) == digest for path, digest in data["source_sha256"].items()), "child source hashes differ from frozen protocol")
    expected_cases = [(257, False), (257, True), (1024, False), (1024, True)]
    require(len(data["cases"]) == len(expected_cases), "case count mismatch")
    observations, fingerprints = [], []
    for index, (case, (n, causal)) in enumerate(zip(data["cases"], expected_cases, strict=True)):
        require(case["shape_BHND"] == [1, 2, n, 64] and case["causal"] == causal and case["dtype"] == spec["dtype"], "workload mismatch")
        require(case["seed"] == 1234 + index, "input seed mismatch")
        hashes = case["input_sha256"]
        require(set(hashes) == {"q", "k", "v"} and all(len(value) == 64 and all(c in "0123456789abcdef" for c in value) for value in hashes.values()), "invalid input byte hashes")
        fingerprints.append({"shape": case["shape_BHND"], "causal": causal, "seed": case["seed"], "strides": case["strides"], "input_sha256": hashes})
        rows = case["implementations"]
        require(len(rows) == len(METHODS) and {row["name"] for row in rows} == set(METHODS), "missing or duplicate implementation")
        require(len(case["round_orders"]) == SETTINGS["rounds"], "round count mismatch")
        for row in rows:
            observation = {"run": spec["name"], "pid": pid, "dtype": spec["dtype"], "shape_BHND": case["shape_BHND"], "causal": causal,
                           "implementation": row["name"], "status": row["status"], "error": row.get("error", ""), "median_ms": None, "sample_count": len(row["samples"])}
            if row["status"] == "measured":
                samples = row["samples"]
                require(len(samples) == SETTINGS["rounds"] * SETTINGS["samples"], "raw sample count mismatch")
                require(len({(s["round"], s["sample_index"]) for s in samples}) == len(samples), "duplicate raw samples")
                for sample in samples:
                    require(0 <= sample["round"] < SETTINGS["rounds"] and 0 <= sample["sample_index"] < SETTINGS["samples"], "invalid sample index")
                    require(math.isfinite(sample["graph_ms"]) and sample["graph_ms"] > 0 and sample["per_call_ms"] == sample["graph_ms"] / SETTINGS["inner_repeats"], "invalid graph/per-call units")
                    require(case["round_orders"][sample["round"]]["order"][sample["order"]] == row["name"], "sample order mismatch")
                median = statistics.median(s["per_call_ms"] for s in samples)
                require(math.isclose(median, row["summary"]["median_ms"], rel_tol=1e-12), "median does not match raw samples")
                observation["median_ms"] = median
            else:
                require(not row["required"] and bool(row.get("error")), "required failure or undocumented unsupported backend")
            observations.append(observation)
    return observations, fingerprints


def summarize_observations(observations, expected_processes):
    groups, cases = defaultdict(list), defaultdict(dict)
    seen = set()
    for row in observations:
        key = (row["dtype"], tuple(row["shape_BHND"]), row["causal"], row["implementation"])
        require((key, row["run"]) not in seen, "duplicate process observation")
        seen.add((key, row["run"]))
        groups[key].append(row)
        cases[(row["dtype"], tuple(row["shape_BHND"]), row["causal"], row["run"])][row["implementation"]] = row
    summaries = []
    for (dtype, shape, causal, method), rows in sorted(groups.items()):
        measured = [row for row in rows if row["status"] == "measured"]
        values = [row["median_ms"] for row in measured]
        summaries.append({"dtype": dtype, "shape_BHND": list(shape), "causal": causal, "implementation": method,
                          "expected_processes": expected_processes, "process_medians_ms": [{"run": r["run"], "pid": r["pid"], "value": r["median_ms"]} for r in measured],
                          "statistics_ms": process_statistics(values), "unavailable": [{"run": r["run"], "status": r["status"], "error": r["error"]} for r in rows if r["status"] != "measured"]})
    paired = defaultdict(list)
    for (dtype, shape, causal, run), methods in cases.items():
        for label, baseline, candidate in PAIRS:
            values = paired[(dtype, shape, causal, label, baseline, candidate)]
            if all(name in methods and methods[name]["status"] == "measured" for name in (baseline, candidate)):
                values.append({"run": run, "value": methods[baseline]["median_ms"] / methods[candidate]["median_ms"]})
    ratios = [
        {"dtype": dtype, "shape_BHND": list(shape), "causal": causal, "comparison": label, "baseline": baseline, "candidate": candidate,
         "expected_processes": expected_processes, "process_ratios": values, "statistics": process_statistics([v["value"] for v in values])}
        for (dtype, shape, causal, label, baseline, candidate), values in sorted(paired.items())
    ]
    return summaries, ratios


def export_summary_csv(path, summaries):
    with path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["dtype", "shape_BHND", "causal", "implementation", "expected_processes", "measured_processes", "median_of_process_medians_us", "min_process_median_us", "max_process_median_us", "unavailable_processes"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            stats = row["statistics_ms"]
            writer.writerow({"dtype": row["dtype"], "shape_BHND": "x".join(map(str, row["shape_BHND"])), "causal": row["causal"], "implementation": row["implementation"],
                             "expected_processes": row["expected_processes"], "measured_processes": stats["n_processes"],
                             "median_of_process_medians_us": None if stats["median"] is None else stats["median"] * 1000,
                             "min_process_median_us": None if stats["min"] is None else stats["min"] * 1000,
                             "max_process_median_us": None if stats["max"] is None else stats["max"] * 1000,
                             "unavailable_processes": len(row["unavailable"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3, help="fresh processes per dtype, fixed before measurement, 2..5")
    args = parser.parse_args()
    try:
        plan = make_run_plan(args.repeats)
    except ValueError as exc:
        parser.error(str(exc))
    cohort_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
    directory = (ROOT / "results" / "attention_repeats" / cohort_id).resolve()
    require(directory.is_relative_to(ROOT.resolve()), "repeat output resolves outside the project")
    directory.mkdir(parents=True, exist_ok=False)
    pinned = file_hashes()
    protocol = {"cohort_id": cohort_id, "registered_at_utc": utc_now(), "parent_pid": os.getpid(), "python": sys.executable,
                "settings": SETTINGS, "repeats_per_dtype": args.repeats, "triton_configurations": {c.name: c.parameters() for c in get_attention_configs("k-stages")},
                "fixed_comparisons": [{"name": label, "baseline": first, "candidate": second} for label, first, second in PAIRS],
                "pinned_files_sha256": pinned, "run_plan": plan,
                "policy": "Serial fresh subprocesses; retain every run including failures; no retries, outlier removal, ranking, tuning or default changes",
                "scope": "Same GPU/environment/project compilation caches; warmed CUDA Graph replay; process medians are summary units, not E2E request times or independent machine trials"}
    write_json(directory / "protocol.json", protocol)
    state = {"cohort_id": cohort_id, "protocol_sha256": hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest(),
             "runs": [], "summaries": [], "paired_ratios": [], "completed": False, "passed": False}
    target = directory / "summary.json"
    write_json(target, state)
    observations, inputs, environment, identities = [], {}, None, set()
    for spec in plan:
        if file_hashes() != pinned:
            state["error"] = "Pinned source/dependency files changed; remaining registered runs not executed"
            break
        run_dir = directory / spec["name"]
        run_dir.mkdir(exist_ok=False)
        command = [sys.executable, str(ROOT / "tools/attention_benchmark.py")]
        for key, value in {**SETTINGS, "dtype": spec["dtype"], "order_seed": spec["order_seed"], "output_dir": str(run_dir)}.items():
            command += ["--" + key.replace("_", "-"), str(value)]
        record = {**spec, "command": command, "started_at_utc": utc_now(), "report": str((run_dir / "attention_k_stages_benchmark.json").relative_to(ROOT)), "status": "running"}
        state["runs"].append(record)
        write_json(target, state)
        print(f"START {spec['name']} order_seed={spec['order_seed']}", flush=True)
        try:
            with (run_dir / "process.log").open("x", encoding="utf-8") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                record["pid"] = child.pid
                write_json(target, state)
                try:
                    record["returncode"] = child.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise RuntimeError("child exceeded the fixed 300-second safety timeout")
            require(record["returncode"] == 0, f"child returned {record['returncode']}")
            report_path = ROOT / record["report"]
            data = json.loads(report_path.read_text(encoding="utf-8"))
            rows, fingerprints = validate_report(data, spec, child.pid, pinned)
            require(file_hashes() == pinned, "pinned source changed while child was running")
            identity = (data["process"]["pid"], data["process"]["run_id"])
            require(all(identity[0] != previous[0] and identity[1] != previous[1] for previous in identities), "process identity reused")
            env = {key: data[key] for key in ("gpu", "compute_capability", "torch", "torch_cuda_build", "triton", "cudnn")}
            require(environment is None or environment == env, "environment differs between processes")
            require(spec["dtype"] not in inputs or inputs[spec["dtype"]] == fingerprints, "input bytes/strides differ between repeats of a dtype")
            environment = env
            inputs[spec["dtype"]] = fingerprints
            identities.add(identity)
            observations.extend(rows)
            record.update({"status": "validated", "process_run_id": identity[1], "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                           "csv_sha256": hashlib.sha256(report_path.with_suffix(".csv").read_bytes()).hexdigest(), "observations": len(rows)})
        except Exception as exc:
            record.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        record["finished_at_utc"] = utc_now()
        write_json(target, state)
        print(f"END {spec['name']} pid={record.get('pid')} status={record['status']} {record.get('error', '')}", flush=True)
    summaries, ratios = summarize_observations(observations, args.repeats)
    state.update({"environment": environment, "input_fingerprints": inputs, "summaries": summaries, "paired_ratios": ratios,
                  "observation_count": len(observations), "raw_sample_count": sum(row["sample_count"] for row in observations),
                  "completed": len(state["runs"]) == len(plan), "finished_at_utc": utc_now(),
                  "passed": len(state["runs"]) == len(plan) and all(row["status"] == "validated" for row in state["runs"]) and file_hashes() == pinned})
    write_json(target, state)
    export_summary_csv(directory / "summary.csv", summaries)
    print("Saved:", target, flush=True)
    return 0 if state["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
