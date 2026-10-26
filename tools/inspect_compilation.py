"""导出 Matmul 或 Attention 固定对照的编译产物；不是编译器源码修改。

参考入口：triton-lang/triton 的 python/triton/compiler/compiler.py。
实际使用项目安装的 Triton 版本，读取真实 CompiledKernel.asm，
不把 GitHub main 的代码直接安装到当前环境。
"""

import argparse
import datetime as dt
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache" / "triton"))

import torch
import triton

from kernel_lab.attention_experiments import ATTENTION_EXPERIMENTS, K_STAGE_PAIRS, get_attention_configs
from kernel_lab.attention_reference import dense_attention
from kernel_lab.attention_triton import _attention_fwd_kernel
from kernel_lab.matmul import _matmul_kernel


STAGES = {"ttir": "ttir.mlir", "ttgir": "ttgir.mlir", "llir": "llvm.ll", "ptx": "kernel.ptx"}


def dump_artifacts(compiled, case_dir):
    if not hasattr(compiled, "asm"):
        raise RuntimeError("Installed Triton did not return an inspectable CompiledKernel")
    case_dir.mkdir(parents=True, exist_ok=True)
    files, texts = {}, {}
    for stage, filename in STAGES.items():
        if stage not in compiled.asm:
            raise RuntimeError(f"Compiled stage unavailable: {stage}; actual={list(compiled.asm)}")
        text = compiled.asm[stage]
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"Compiled stage {stage} is not nonempty text")
        destination = case_dir / filename
        destination.write_text(text, encoding="utf-8")
        files[stage] = {"path": str(destination.relative_to(ROOT)), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "lines": len(text.splitlines())}
        texts[stage] = text
    binary = compiled.asm.get("cubin")
    if isinstance(binary, (bytes, bytearray)):
        destination = case_dir / "kernel.cubin"
        destination.write_bytes(binary)
        files["cubin"] = {"path": str(destination.relative_to(ROOT)), "sha256": hashlib.sha256(binary).hexdigest(), "bytes": len(binary)}
    return files, texts


def compiled_resources(compiled):
    return {
        "shared_memory_bytes": getattr(compiled.metadata, "shared", None),
        "n_regs_driver_reported": getattr(compiled, "n_regs", None),
        "n_spills_driver_reported": getattr(compiled, "n_spills", None),
        "num_warps": getattr(compiled.metadata, "num_warps", None),
        "num_ctas": getattr(compiled.metadata, "num_ctas", None),
        "num_stages_compiler_metadata": getattr(compiled.metadata, "num_stages", None),
    }


def compile_case(a, b, reference, config, output_root):
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    bm, bn, bk = config["block_m"], config["block_n"], config["block_k"]
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    compiled = _matmul_kernel[grid](
        a, b, out, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=config["num_warps"], num_stages=config["num_stages"],
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference, rtol=2e-3, atol=2e-3)
    case_dir = output_root / f"bm{bm}_bn{bn}_bk{bk}_w{config['num_warps']}_s{config['num_stages']}"
    files, texts = dump_artifacts(compiled, case_dir)
    difference = out.float() - reference.float()
    record = {
        "configuration": config, "grid": list(grid), "correctness_passed": True,
        "max_abs_error": difference.abs().max().item(), "rmse": difference.square().mean().sqrt().item(),
        "rtol": 2e-3, "atol": 2e-3, "compiled_target": str(compiled.metadata.target),
        "resources": compiled_resources(compiled), "files": files,
    }
    (case_dir / "metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record, texts


def run_matmul():
    if not torch.cuda.is_available():
        raise RuntimeError("A real CUDA GPU is required for compilation and correctness validation")
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    m, n, k = 127, 257, 65
    a = torch.randn((m, k), device="cuda", dtype=torch.float16)
    b = torch.randn((k, n), device="cuda", dtype=torch.float16)
    reference = (a.float() @ b.float()).half()
    output_root = ROOT / "results" / "ir"
    output_root.mkdir(parents=True, exist_ok=True)
    configs = [
        {"block_m": 32, "block_n": 32, "block_k": 32, "num_warps": 4, "num_stages": 2},
        {"block_m": 64, "block_n": 32, "block_k": 32, "num_warps": 4, "num_stages": 2},
    ]
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "compilation artifact inspection; not compiler-source modification and not a performance benchmark",
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__, "triton": triton.__version__,
        "shape_MNK": [m, n, k], "dtype": "float16", "accumulation_dtype": "float32",
        "changed_variable": "BLOCK_M: 32 -> 64; all other explicit tile/launch settings fixed",
        "kernel_source_sha256": hashlib.sha256((ROOT / "kernel_lab" / "matmul.py").read_bytes()).hexdigest(),
        "notes": [
            "PTX is a virtual ISA representation, not a SASS disassembly",
            "IR diffs may include symbol or location metadata; not every changed line is an optimization",
            "Resource metadata and line counts alone do not establish which configuration is faster",
        ],
        "cases": [], "diffs": {}, "passed": False,
    }
    texts = []
    for config in configs:
        record, stages = compile_case(a, b, reference, config, output_root)
        report["cases"].append(record)
        texts.append(stages)
        print(f"BLOCK_M={config['block_m']}: correctness PASS; resources={record['resources']}", flush=True)
    for stage in STAGES:
        diff = "".join(difflib.unified_diff(
            texts[0][stage].splitlines(keepends=True), texts[1][stage].splitlines(keepends=True),
            fromfile=f"BLOCK_M_32/{STAGES[stage]}", tofile=f"BLOCK_M_64/{STAGES[stage]}",
        ))
        destination = output_root / f"{stage}.diff"
        destination.write_text(diff, encoding="utf-8")
        report["diffs"][stage] = {"path": str(destination.relative_to(ROOT)), "different": texts[0][stage] != texts[1][stage]}
    report["passed"] = True
    destination = output_root / "comparison.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved:", destination)


def run_attention(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A real CUDA GPU is required")
    n = args.seq_len if args.seq_len is not None else (257 if args.experiment == "query" else 1024)
    causal = args.causal == "true" if args.causal is not None else args.experiment == "query"
    seed = args.seed if args.seed is not None else 1234 + {257: 0, 1024: 2}.get(n, 0) + int(causal)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    shape = (1, 2, n, 64)
    batch, heads, n, d = shape
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    tolerance = {"rtol": 2e-3, "atol": 2e-3} if dtype == torch.float16 else {"rtol": 2e-2, "atol": 2e-2}
    q, k, v = (torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3))
    reference = dense_attention(q, k, v, causal=causal)
    legacy_case = args.experiment == "query" and n == 257 and causal and args.dtype == "float16" and seed == 1235
    if legacy_case:
        output_root = ROOT / "results" / "attention_ir"
    else:
        label = f"{args.dtype}_b{batch}_h{heads}_n{n}_d{d}_{'causal' if causal else 'noncausal'}_seed{seed}"
        output_root = ROOT / "results" / f"attention_ir_{args.experiment.replace('-', '_')}" / label
    output_root.mkdir(parents=True, exist_ok=True)
    configs = get_attention_configs(args.experiment)
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "Attention compilation artifact inspection, not a performance or hardware-counter measurement",
        "gpu": torch.cuda.get_device_name(0), "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__, "triton": triton.__version__,
        "shape_BHND": list(shape), "dtype": args.dtype, "causal": causal, "seed": seed,
        "experiment": args.experiment,
        "changed_variable": "BLOCK_Q only" if args.experiment == "query" else "Fixed K x stages design; each reported pair changes one parameter only",
        "source_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in ("kernel_lab/attention_triton.py", "kernel_lab/attention_reference.py", "kernel_lab/attention_experiments.py", "tools/inspect_compilation.py")
        },
        "notes": ["PTX is not final SASS", "Resource fields do not by themselves establish a bottleneck", "Requested stages do not prove effective load/compute overlap", "Not a compiler-source modification"],
        "cases": [], "diffs": {}, "comparisons": [], "passed": False,
    }
    target = output_root / "comparison.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    texts = {}
    for definition in configs:
        config = definition.parameters()
        out = torch.empty_like(q)
        bq, bk = config["block_q"], config["block_k"]
        grid = (triton.cdiv(n, bq), batch * heads)
        compiled = _attention_fwd_kernel[grid](
            q, k, v, out, *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            N=n, H=heads, D=d, SCALE=1.0 / math.sqrt(d), CAUSAL=causal,
            BLOCK_Q=bq, BLOCK_K=bk, num_warps=config["num_warps"], num_stages=config["num_stages"],
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out, reference, **tolerance)
        directory = output_root / f"bq{bq}_bk{bk}_w{config['num_warps']}_s{config['num_stages']}"
        files, stages = dump_artifacts(compiled, directory)
        delta = out.float() - reference.float()
        record = {
            "name": definition.name, "configuration": config, "grid": list(grid), "correctness_passed": True,
            "max_abs_error": delta.abs().max().item(), "rmse": delta.square().mean().sqrt().item(),
            **tolerance, "compiled_target": str(compiled.metadata.target),
            "resources": compiled_resources(compiled), "files": files,
        }
        (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        report["cases"].append(record)
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        texts[definition.name] = stages
        print(f"{definition.name}: correctness PASS; resources={record['resources']}", flush=True)
    if args.experiment == "query":
        pairs = (("query", configs[0].name, configs[1].name, "block_q"),)
    else:
        pairs = K_STAGE_PAIRS
    by_name = {config.name: config for config in configs}
    for pair_name, first, second, changed in pairs:
        first_parameters = by_name[first].parameters()
        second_parameters = by_name[second].parameters()
        actual_changes = [key for key in first_parameters if first_parameters[key] != second_parameters[key]]
        if actual_changes != [changed]:
            raise RuntimeError(f"Confounded comparison: {pair_name}: {actual_changes}")
        pair = {"name": pair_name, "from": first, "to": second, "changed_parameter": changed, "diffs": {}}
        diff_root = output_root if args.experiment == "query" else output_root / "pairs" / pair_name
        diff_root.mkdir(parents=True, exist_ok=True)
        for stage in STAGES:
            diff = "".join(difflib.unified_diff(
                texts[first][stage].splitlines(keepends=True), texts[second][stage].splitlines(keepends=True),
                fromfile=f"{first}/{STAGES[stage]}", tofile=f"{second}/{STAGES[stage]}",
            ))
            path = diff_root / f"{stage}.diff"
            path.write_text(diff, encoding="utf-8")
            pair["diffs"][stage] = {"path": str(path.relative_to(ROOT)), "different": texts[first][stage] != texts[second][stage]}
        report["comparisons"].append(pair)
        if args.experiment == "query":
            report["diffs"] = pair["diffs"]
    report["passed"] = True
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved:", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=["matmul", "attention"], default="matmul")
    parser.add_argument("--experiment", choices=list(ATTENTION_EXPERIMENTS), default="query")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--causal", choices=["false", "true"], default=None)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.seq_len is not None and not 1 <= args.seq_len <= 4096:
        parser.error("seq-len must be in 1..4096")
    if args.seed is not None and not 0 <= args.seed < 2**64:
        parser.error("seed must be in 0..2**64-1")
    if args.operator == "attention":
        run_attention(args)
    else:
        if args.experiment != "query" or args.seq_len is not None or args.causal is not None or args.dtype != "float16" or args.seed is not None:
            parser.error("experiment, seq-len, causal, dtype and seed options require --operator attention")
        run_matmul()


if __name__ == "__main__":
    main()
