"""对照真正的 Triton Attention 前向与三个数学参考。

只做正确性演示，不将 Python/JIT 首次耗时或临时张量大小写成加速结果。
"""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import triton
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernel_lab.attention_reference import dense_attention, online_attention
from kernel_lab.attention_triton import triton_attention


DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
TOLERANCES = {
    "float16": {"rtol": 2e-3, "atol": 2e-3},
    "bfloat16": {"rtol": 2e-2, "atol": 2e-2},
}


def error_metrics(actual, expected):
    diff = actual.double() - expected.double()
    return {"max_abs_error": diff.abs().max().item(), "rmse": diff.square().mean().sqrt().item()}


def make_inputs(b, h, n, d, dtype, layout):
    if layout == "contiguous":
        return tuple(torch.randn((b, h, n, d), device="cuda", dtype=dtype) for _ in range(3))
    q = torch.randn((b, n, h, d), device="cuda", dtype=dtype).permute(0, 2, 1, 3)
    k = torch.randn((b, h, n, d * 2), device="cuda", dtype=dtype)[..., ::2]
    v = torch.randn((b, h, d, n), device="cuda", dtype=dtype).transpose(-1, -2)
    return q, k, v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=257)
    parser.add_argument("--head-dim", type=int, choices=[16, 32, 64, 128], default=64)
    parser.add_argument("--batch", type=int, choices=[1, 2], default=1)
    parser.add_argument("--heads", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument("--block-q", type=int, choices=[16, 32, 64], default=32)
    parser.add_argument("--block-k", type=int, choices=[16, 32, 64], default=32)
    parser.add_argument("--num-warps", type=int, choices=[4, 8], default=4)
    parser.add_argument("--num-stages", type=int, choices=[1, 2], default=1)
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--layout", choices=["contiguous", "strided"], default="contiguous")
    args = parser.parse_args()
    if not 1 <= args.seq_len <= 512:
        parser.error("demo is capped at N<=512 for dense/online references; kernel scope is N<=4096")
    if not torch.cuda.is_available():
        raise RuntimeError("a real CUDA GPU is required")

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    q, k, v = make_inputs(args.batch, args.heads, args.seq_len, args.head_dim, DTYPES[args.dtype], args.layout)
    source_paths = ["kernel_lab/attention_triton.py", "kernel_lab/attention_reference.py", "kernel_lab/_validation.py", "tools/attention_triton_demo.py"]
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "implementation": "Triton tiled self-attention forward",
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__, "triton": triton.__version__, "torch_cuda_build": torch.version.cuda,
        "shape_BHND": list(q.shape), "dtype": args.dtype, "layout": args.layout,
        "strides": {"q": list(q.stride()), "k": list(k.stride()), "v": list(v.stride())},
        "configuration": {"block_q": args.block_q, "block_k": args.block_k, "num_warps": args.num_warps, "num_stages": args.num_stages},
        "numeric_policy": {
            "dot_accumulation": "float32",
            "softmax_and_rescaling": "float32",
            "probability_operand_for_PV": args.dtype,
            "output": args.dtype,
        },
        "reference_backend": "PyTorch SDPA MATH explicitly selected; dense and online references also checked",
        "tolerances": TOLERANCES[args.dtype],
        "scope": "forward only; square equal-shape Q/K/V; finite inputs with scores representable in FP32; no GQA/dropout/extra mask/KV cache/backward",
        "timing_performed": False,
        "performance_claim": None,
        "source_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in source_paths},
        "cases": [], "passed": False,
    }
    try:
        for causal in (False, True):
            output = triton_attention(q, k, v, causal=causal, block_q=args.block_q, block_k=args.block_k, num_warps=args.num_warps, num_stages=args.num_stages)
            dense = dense_attention(q, k, v, causal=causal)
            online = online_attention(q, k, v, causal=causal, block_q=args.block_q, block_k=args.block_k)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                sdpa = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
            if not torch.isfinite(output).all().item():
                raise AssertionError("Triton output contains nonfinite values")
            record = {"causal": causal, "passed": False, "references": {}}
            for name, reference in (("dense", dense), ("online", online), ("sdpa_math", sdpa)):
                torch.testing.assert_close(output, reference, **TOLERANCES[args.dtype])
                record["references"][name] = error_metrics(output, reference)
            record["passed"] = True
            report["cases"].append(record)
            print(f"causal={causal}: PASS; Triton/SDPA max_abs={record['references']['sdpa_math']['max_abs_error']:.8g}", flush=True)
        torch.cuda.synchronize()
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    destination = ROOT / "results" / "attention_triton.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved:", destination)
    if not report["passed"]:
        print(report["error"], file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
