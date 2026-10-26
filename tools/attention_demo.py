"""运行 Attention 数学参考与分块递推对照，记录误差和实际分块轨迹。

不计时、不宣称性能提升；score_elements 是实际临时分数张量的逻辑元素数，
不是 GPU 峰值显存、Shared Memory 用量或硬件访存计数。
"""

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernel_lab.attention_reference import dense_attention, online_attention


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
TOLERANCES = {
    "float32": {"rtol": 1e-4, "atol": 1e-5},
    "float16": {"rtol": 2e-3, "atol": 2e-3},
    "bfloat16": {"rtol": 2e-2, "atol": 2e-2},
}


def error_metrics(actual, expected):
    difference = actual.double() - expected.double()
    return {
        "max_abs_error": difference.abs().max().item(),
        "rmse": difference.square().mean().sqrt().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=257)
    parser.add_argument("--head-dim", type=int, choices=[16, 32, 64, 128], default=64)
    parser.add_argument("--block-q", type=int, default=32)
    parser.add_argument("--block-k", type=int, default=64)
    parser.add_argument("--dtype", choices=DTYPES, default="float32")
    args = parser.parse_args()
    if not 1 <= args.seq_len <= 512:
        parser.error("this small reference demo accepts sequence lengths 1..512")
    if args.block_q <= 0 or args.block_k <= 0:
        parser.error("block sizes must be positive")
    if math.ceil(args.seq_len / args.block_q) * math.ceil(args.seq_len / args.block_k) > 4096:
        parser.error("too many traced blocks; increase the block sizes")
    if not torch.cuda.is_available():
        raise RuntimeError("this demonstration must run on a real CUDA GPU")

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    shape = (1, 2, args.seq_len, args.head_dim)
    dtype = DTYPES[args.dtype]
    q, k, v = (torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3))
    source = ROOT / "kernel_lab" / "attention_reference.py"
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "implementation": "PyTorch dense and blocked Online Softmax references, NOT a Triton Attention kernel",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "shape_BHND": list(shape),
        "dtype": args.dtype,
        "accumulation_dtype": "float32",
        "block_q": args.block_q,
        "block_k": args.block_k,
        "dropout_p": 0.0,
        "sdpa_backend": "MATH explicitly selected",
        "tolerances": TOLERANCES[args.dtype],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scope": "forward-only square self-attention; finite inputs; no GQA/extra mask/KV cache/backward",
        "timing_performed": False,
        "memory_note": "score tensor element counts are structural observations, not measured peak VRAM or hardware traffic",
        "cases": [],
        "passed": False,
    }
    try:
        for causal in (False, True):
            trace = []
            dense = dense_attention(q, k, v, causal=causal)
            online = online_attention(q, k, v, causal=causal, block_q=args.block_q, block_k=args.block_k, trace=trace)
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                sdpa = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
            for actual, expected in ((dense, sdpa), (online, sdpa), (online, dense)):
                torch.testing.assert_close(actual, expected, **TOLERANCES[args.dtype])
            largest = max(trace, key=lambda item: item["score_elements"])
            record = {
                "causal": causal,
                "dense_vs_sdpa_math": error_metrics(dense, sdpa),
                "online_vs_sdpa_math": error_metrics(online, sdpa),
                "online_vs_dense": error_metrics(online, dense),
                "dense_score_elements": shape[0] * shape[1] * args.seq_len**2,
                "largest_block_score_shape": largest["score_shape"],
                "largest_block_score_elements": largest["score_elements"],
                "block_count": len(trace),
                "trace": trace,
            }
            report["cases"].append(record)
            print(f"causal={causal}: PASS; online/SDPA max_abs={record['online_vs_sdpa_math']['max_abs_error']:.8g}; largest score block={record['largest_block_score_shape']}; blocks={len(trace)}", flush=True)
        torch.cuda.synchronize()
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    output = ROOT / "results" / "attention_reference.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved:", output)
    if not report["passed"]:
        print(report["error"], file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
