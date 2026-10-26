"""入门级真实 GPU 计时：保留原始样本，不预设加速比。

这里测的是预热后的 Python 调用所包围的 CUDA event 时间区间：
包含设备工作及可能的主机提交空隙，不是 Nsight 逐内核硬件时长，
也不是业务端到端延迟。JIT 首次编译单独记录，不计入稳态样本。
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache" / "triton"))

import numpy as np
import torch
import triton

from kernel_lab import matmul, softmax, vector_add


SCOPE = "warmed Python callable timed with CUDA events; device work plus possible host submission gaps; excludes initial JIT; not application end-to-end"


def measure(fn, reference, warmup, samples, rtol, atol):
    torch.cuda.synchronize()
    first_start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    first_call_ms = (time.perf_counter() - first_start) * 1000
    torch.testing.assert_close(result, reference, rtol=rtol, atol=atol)
    difference = result.float() - reference.float()
    max_abs = difference.abs().max().item()
    rmse = difference.square().mean().sqrt().item()

    for _ in range(warmup):
        result = fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(samples)]
    durations = []
    with torch.inference_mode():
        for start, end in events:
            start.record()
            result = fn()
            end.record()
            end.synchronize()
            durations.append(start.elapsed_time(end))
    if not all(np.isfinite(x) and x > 0 for x in durations):
        raise RuntimeError(f"invalid timing samples: {durations}")
    return {
        "first_call_wall_ms_including_possible_jit": first_call_ms,
        "median_ms": float(np.median(durations)),
        "p95_ms": float(np.percentile(durations, 95)),
        "min_ms": min(durations),
        "samples_ms": durations,
        "max_abs_error": max_abs,
        "rmse": rmse,
        "rtol": rtol,
        "atol": atol,
    }


def cases():
    for size in (4097, 65536, 1048576):
        x = torch.randn(size, device="cuda", dtype=torch.float32)
        y = torch.randn_like(x)
        yield "vector_add", str(size), "float32", lambda x=x, y=y: vector_add(x, y), lambda x=x, y=y: x + y, x + y, 0.0, 0.0
    for shape in ((33, 257), (256, 128), (256, 1024)):
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        ref = torch.softmax(x, dim=-1)
        yield "softmax", "x".join(map(str, shape)), "float32", lambda x=x: softmax(x), lambda x=x: torch.softmax(x, dim=-1), ref, 2e-5, 1e-6
    for m, n, k in ((127, 257, 65), (128, 128, 128), (256, 256, 256), (512, 512, 512)):
        a = torch.randn((m, k), device="cuda", dtype=torch.float16)
        b = torch.randn((k, n), device="cuda", dtype=torch.float16)
        ref = (a.float() @ b.float()).half()
        yield "matmul", f"M{m}_N{n}_K{k}", "float16", lambda a=a, b=b: matmul(a, b), lambda a=a, b=b: a @ b, ref, 2e-3, 2e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 5:
        parser.error("warmup must be >= 1 and samples must be >= 5")
    if not torch.cuda.is_available():
        raise RuntimeError("real CUDA GPU required; no CPU timing fallback")
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.set_float32_matmul_precision("highest")
    # 与自写核函数的 FP32 累加语义对齐，而不是放宽测试误差。
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": SCOPE,
        "limitations": [
            "Entry-level timing, not a controlled hardware microbenchmark",
            "Current desktop activity and GPU clock changes may affect timings",
            "P95 is computed from the recorded sample count, not a service SLA",
            "No claim of outperforming tuned libraries or changing compiler source",
        ],
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "torch_cuda_build": torch.version.cuda,
        "seed": 1234,
        "warmup": args.warmup,
        "samples": args.samples,
        "precision_policy": {"float32_matmul_precision": "highest", "allow_fp16_reduced_precision_reduction": False, "allow_bf16_reduced_precision_reduction": False, "allow_fp16_accumulation": False},
        "matmul_config": {"block_m": 32, "block_n": 32, "block_k": 32, "num_warps": 4, "num_stages": 2},
        "kernel_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "kernel_lab").glob("*.py"))},
        "results": [],
    }
    for operation, shape, dtype, custom, baseline, reference, rtol, atol in cases():
        for implementation, fn in (("torch", baseline), ("triton", custom)):
            row = {"operation": operation, "shape": shape, "dtype": dtype, "implementation": implementation}
            row.update(measure(fn, reference, args.warmup, args.samples, rtol, atol))
            report["results"].append(row)
            print(f"{operation:10s} {shape:22s} {implementation:7s} median={row['median_ms'] * 1000:9.3f} us p95={row['p95_ms'] * 1000:9.3f} us max_abs={row['max_abs_error']:.6g}", flush=True)
    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["operation", "shape", "dtype", "implementation", "median_ms", "p95_ms", "min_ms", "max_abs_error", "rmse"]
    with (output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["results"])
    print(f"Saved {len(report['results'])} measured rows to results/benchmark.json and results/benchmark.csv")


if __name__ == "__main__":
    main()
