"""Attention CUDA Graph 公平计时：显式后端、正确性校验、原始样本。

不将朴素数学公式称为 PyTorch 最优实现；不支持的后端明确记录，
不会回退到数学后端。重放均摊时间不等于业务端到端延迟。
"""

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import uuid
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernel_lab.attention_experiments import ATTENTION_EXPERIMENTS, get_attention_configs
from kernel_lab.attention_reference import dense_attention
from kernel_lab.attention_triton import triton_attention
from kernel_lab.measurement import capture_callable, sample_captured, summarize_samples


TOLERANCES = {"float16": {"rtol": 2e-3, "atol": 2e-3}, "bfloat16": {"rtol": 2e-2, "atol": 2e-2}}


def dense_formula_unchecked(q, k, v, *, causal=False):
    """捕获友好的数学基线；输入校验在捕获外做，不调用 .item()。"""
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = (qf @ kf.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
    if causal:
        pos = torch.arange(q.shape[-2], device=q.device)
        scores = scores.masked_fill(pos[None, :] > pos[:, None], -torch.inf)
    return (torch.softmax(scores, dim=-1) @ vf).to(q.dtype)


def sdpa_forced(q, k, v, *, causal, backend):
    with sdpa_kernel(backends=[backend]):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)


def implementations(q, k, v, causal, experiment="query"):
    methods = [
        ("dense_fp32_formula", lambda: dense_formula_unchecked(q, k, v, causal=causal), True,
         "explicit FP32 scores/probabilities/PV, cast output; not an optimized-library baseline"),
        ("sdpa_math", lambda: sdpa_forced(q, k, v, causal=causal, backend=SDPBackend.MATH), True,
         "SDPA MATH only; no automatic backend selection"),
        ("sdpa_flash", lambda: sdpa_forced(q, k, v, causal=causal, backend=SDPBackend.FLASH_ATTENTION), False,
         "SDPA FLASH_ATTENTION only; unsupported cases are recorded, not silently replaced"),
        ("sdpa_cudnn", lambda: sdpa_forced(q, k, v, causal=causal, backend=SDPBackend.CUDNN_ATTENTION), False,
         "SDPA CUDNN_ATTENTION only; unsupported cases are recorded, not silently replaced"),
    ]
    for config in get_attention_configs(experiment):
        methods.append((
            config.name,
            lambda config=config: triton_attention(q, k, v, causal=causal, **config.parameters()),
            True,
            f"BLOCK_Q={config.block_q}, BLOCK_K={config.block_k}, warps={config.num_warps}, "
            f"stages={config.num_stages}; probability operand cast to input dtype; fixed comparison only",
        ))
    return methods


def telemetry():
    command = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    fields = "name,driver_version,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,pstate,utilization.gpu"
    try:
        result = subprocess.run([command, f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        return {"fields": fields, "returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except Exception as exc:
        return {"unavailable": f"{type(exc).__name__}: {exc}"}


def error_metrics(actual, expected):
    delta = actual.double() - expected.double()
    return {"max_abs_error": delta.abs().max().item(), "rmse": delta.square().mean().sqrt().item()}


def build_case(shape, causal, dtype, args, case_index):
    torch.manual_seed(1234 + case_index)
    torch.cuda.manual_seed_all(1234 + case_index)
    q, k, v = (torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3))
    reference = dense_attention(q, k, v, causal=causal)
    captured = {}
    rows = []
    result = {
        "shape_BHND": list(shape), "causal": causal,
        "dtype": args.dtype, "seed": 1234 + case_index,
        "strides": {"q": list(q.stride()), "k": list(k.stride()), "v": list(v.stride())},
        # 仅在捕获与计时之外复制字节核验；uint8 视图同样适用于 BF16。
        "input_sha256": {
            name: hashlib.sha256(value.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            for name, value in zip(("q", "k", "v"), (q, k, v), strict=True)
        },
        "reference": "dense FP32 mathematical reference cast to input dtype",
        "implementations": rows, "round_orders": [],
    }
    configs = {config.name: config for config in get_attention_configs(args.experiment)}
    triton_baseline = next(iter(configs))
    result["experiment"] = args.experiment
    result["triton_baseline"] = triton_baseline
    for name, fn, required, arithmetic in implementations(q, k, v, causal, args.experiment):
        row = {"name": name, "required": required, "arithmetic": arithmetic,
               "status": "pending", "samples": [], "warnings": []}
        if name in configs:
            row["triton_configuration"] = configs[name].parameters()
        rows.append(row)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                output = fn()
                torch.cuda.synchronize()
            except Exception as exc:
                row["status"] = "preflight_failed"
                row["error"] = f"{type(exc).__name__}: {exc}"
            else:
                try:
                    torch.testing.assert_close(output, reference, **TOLERANCES[args.dtype])
                    row["errors"] = error_metrics(output, reference)
                except Exception as exc:
                    row["status"] = "correctness_failed"
                    row["error"] = f"{type(exc).__name__}: {exc}"
                else:
                    try:
                        graph = capture_callable(fn, calls_per_replay=args.inner_repeats, warmup=args.warmup)
                        torch.testing.assert_close(graph.output, reference, **TOLERANCES[args.dtype])
                        captured[name] = graph
                        row["status"] = "ready"
                    except Exception as exc:
                        row["status"] = "capture_failed"
                        row["error"] = f"{type(exc).__name__}: {exc}"
            row["warnings"] = list(dict.fromkeys(str(item.message) for item in caught))
        if row["status"] != "ready":
            print(f"  {name}: {row['status']}: {row.get('error', '')[:180]}", flush=True)
    index = {row["name"]: row for row in rows}
    for round_id in range(args.rounds):
        names = [name for name in captured if index[name]["status"] == "ready"]
        random.Random(getattr(args, "order_seed", 4321) + 100 * case_index + round_id).shuffle(names)
        result["round_orders"].append({"round": round_id, "order": names})
        for order, name in enumerate(names):
            row = index[name]
            try:
                records = sample_captured(captured[name], samples=args.samples, replay_warmup=3)
                for sample_index, record in enumerate(records):
                    row["samples"].append({"round": round_id, "order": order, "sample_index": sample_index, **record})
            except Exception as exc:
                row["status"] = "measurement_failed"
                row["error"] = f"{type(exc).__name__}: {exc}"
    for row in rows:
        if row["status"] != "ready":
            continue
        if len(row["samples"]) != args.rounds * args.samples:
            raise RuntimeError("sample count does not match configured rounds")
        row["summary"] = summarize_samples([item["per_call_ms"] for item in row["samples"]])
        row["round_medians_ms"] = [
            summarize_samples([item["per_call_ms"] for item in row["samples"] if item["round"] == round_id])["median_ms"]
            for round_id in range(args.rounds)
        ]
        row["status"] = "measured"
    for row in rows:
        if row["status"] != "measured":
            continue
        row["relative_median_ratios"] = {
            baseline: index[baseline]["summary"]["median_ms"] / row["summary"]["median_ms"]
            for baseline in ("sdpa_math", "sdpa_flash", "sdpa_cudnn", triton_baseline)
            if index[baseline]["status"] == "measured"
        }
        print(f"  {row['name']:20s} median={row['summary']['median_ms'] * 1000:9.3f} us p95={row['summary']['p95_ms'] * 1000:9.3f} us", flush=True)
    result["optimized_sdpa_available"] = any(index[name]["status"] == "measured" for name in ("sdpa_flash", "sdpa_cudnn"))
    result["required_methods_passed"] = all(row["status"] == "measured" for row in rows if row["required"])
    del captured
    gc.collect()
    return result


def save_report(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    experiment = report["configuration"].get("experiment", "query")
    get_attention_configs(experiment)
    basename = "attention_benchmark" if experiment == "query" else "attention_k_stages_benchmark"
    target = directory / f"{basename}.json"
    temporary = directory / f"{basename}.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    fields = ["case", "shape_BHND", "causal", "dtype", "implementation", "status", "block_q", "block_k", "num_warps", "num_stages", "sample_count", "median_ms", "p95_ms", "min_ms", "max_abs_error", "ratio_vs_sdpa_flash", "ratio_vs_sdpa_cudnn", "error"]
    with (directory / f"{basename}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case_index, case in enumerate(report["cases"]):
            for row in case["implementations"]:
                summary = row.get("summary", {})
                ratios = row.get("relative_median_ratios", {})
                configuration = row.get("triton_configuration", {})
                writer.writerow({
                    "case": case_index, "shape_BHND": "x".join(map(str, case["shape_BHND"])),
                    "causal": case["causal"], "dtype": case["dtype"], "implementation": row["name"], "status": row["status"],
                    "block_q": configuration.get("block_q"), "block_k": configuration.get("block_k"),
                    "num_warps": configuration.get("num_warps"), "num_stages": configuration.get("num_stages"),
                    "sample_count": summary.get("sample_count"), "median_ms": summary.get("median_ms"),
                    "p95_ms": summary.get("p95_ms"), "min_ms": summary.get("min_ms"),
                    "max_abs_error": row.get("errors", {}).get("max_abs_error"),
                    "ratio_vs_sdpa_flash": ratios.get("sdpa_flash"), "ratio_vs_sdpa_cudnn": ratios.get("sdpa_cudnn"),
                    "error": row.get("error", ""),
                })


def resolve_output_directory(requested):
    """显式输出仅限项目 results 内；默认路径保持原行为。"""
    allowed = (ROOT / "results").resolve()
    if not allowed.is_relative_to(ROOT.resolve()):
        raise ValueError("project results directory must not resolve outside the project")
    directory = allowed if requested is None else Path(requested)
    if not directory.is_absolute():
        directory = ROOT / directory
    directory = directory.resolve()
    if not directory.is_relative_to(allowed):
        raise ValueError("output-dir must stay inside the project results directory")
    if directory.exists() and not directory.is_dir():
        raise ValueError("output-dir points to a file, not a directory")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=list(ATTENTION_EXPERIMENTS), default="query")
    parser.add_argument("--suite", choices=["quick", "standard"], default="quick")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--inner-repeats", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--order-seed", type=int, default=4321)
    parser.add_argument("--output-dir", default=None, help="isolated directory inside project results")
    args = parser.parse_args()
    if not 0 <= args.order_seed < 2**32:
        parser.error("order-seed must be in 0..2**32-1")
    try:
        output = resolve_output_directory(args.output_dir)
    except ValueError as exc:
        parser.error(str(exc))
    if not (1 <= args.rounds <= 10 and 5 <= args.samples <= 1000 and 1 <= args.inner_repeats <= 64 and 1 <= args.warmup <= 100):
        parser.error("rounds 1..10, samples 5..1000, inner-repeats 1..64, warmup 1..100 required")
    if not torch.cuda.is_available():
        raise RuntimeError("a real CUDA GPU is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    shapes = [(1, 2, 257, 64), (1, 2, 1024, 64)]
    if args.suite == "standard":
        shapes += [(1, 4, 2048, 64), (1, 2, 1024, 128)]
    source_paths = ["kernel_lab/measurement.py", "kernel_lab/attention_triton.py", "kernel_lab/attention_reference.py", "kernel_lab/attention_experiments.py", "tools/attention_benchmark.py"]
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "steady-state CUDA Graph replay GPU interval amortized per captured operation; not host/application latency, not isolated individual-kernel time",
        "cache_policy": "same input and captured buffers reused; warmed/hot-cache setting; no cache flush",
        "round_policy": "seeded shuffle of implementation order per round; rounds are within one process, not independent process runs",
        "allocation_policy": "allocation and Python validation happen during capture, not graph replay; GPU conversions in each callable remain in the graph",
        "limitations": ["No fixed GPU clocks", "Desktop activity may interfere", "P95 refers to replay-amortized samples, not request-tail SLA", "Implementations have documented different internal arithmetic paths", "No third-party library baseline installed", "No hardware-counter bottleneck claim"],
        "gpu": torch.cuda.get_device_name(0), "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__, "torch_cuda_build": torch.version.cuda, "triton": triton.__version__, "cudnn": torch.backends.cudnn.version(),
        "configuration": vars(args), "tolerances": TOLERANCES[args.dtype],
        "process": {"pid": os.getpid(), "parent_pid": os.getppid(), "run_id": uuid.uuid4().hex},
        "output_directory": str(output),
        "input_hash_policy": "raw uint8 tensor bytes copied to CPU outside graph capture and timing",
        "triton_configurations": {config.name: config.parameters() for config in get_attention_configs(args.experiment)},
        "comparison_policy": "All predefined configurations are retained; no winner selection or automatic default change. Compare against this run's baseline, not a previous run's absolute timing.",
        "telemetry_before": telemetry(),
        "source_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in source_paths},
        "cases": [], "completed": False, "passed": False,
    }
    save_report(report, output)
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    with torch.inference_mode():
        for shape in shapes:
            for causal in (False, True):
                print(f"CASE shape={shape} causal={causal} dtype={args.dtype}", flush=True)
                report["cases"].append(build_case(shape, causal, dtype, args, len(report["cases"])))
                save_report(report, output)
    report["telemetry_after"] = telemetry()
    report["completed"] = True
    report["passed"] = all(case["required_methods_passed"] for case in report["cases"])
    report["optimized_sdpa_available_all_cases"] = all(case["optimized_sdpa_available"] for case in report["cases"])
    save_report(report, output)
    basename = "attention_benchmark" if args.experiment == "query" else "attention_k_stages_benchmark"
    print(f"Saved {output / (basename + '.json')} and {basename}.csv")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
