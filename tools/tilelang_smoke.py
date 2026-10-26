"""Independent correctness/stream/graph smoke for the isolated TileLang environment."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def _nvcc():
    candidates = [shutil.which("nvcc")]
    candidates += [str(path) for path in Path(sys.prefix).glob("lib/python*/site-packages/nvidia/cu13/bin/nvcc")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            result = subprocess.run([candidate, "--version"], check=True, text=True, capture_output=True)
            return {"path": candidate, "version": result.stdout.strip()}
    raise RuntimeError("No nvcc found in PATH or selected environment's nvidia/cu13/bin")


def _exercise(kernel, inputs, output, reference, *, rtol=2e-2, atol=2e-2):
    import torch

    pointers = [value.data_ptr() for value in inputs] + [output.data_ptr()]
    kernel(*inputs, output)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, reference(*inputs), rtol=rtol, atol=atol)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        inputs[0].fill_(0.125)
        kernel(*inputs, output)
    stream.synchronize()
    torch.testing.assert_close(output, reference(*inputs), rtol=rtol, atol=atol)
    # Warm the executable and DLPack exchange before capture; no compilation in graph.
    with torch.cuda.stream(stream):
        for _ in range(3):
            kernel(*inputs, output)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        kernel(*inputs, output)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, reference(*inputs), rtol=rtol, atol=atol)
    previous = output.clone()
    inputs[0].fill_(0.75)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, reference(*inputs), rtol=rtol, atol=atol)
    if torch.equal(previous, output):
        raise AssertionError("Graph replay did not reflect changed input storage")
    assert pointers == [value.data_ptr() for value in inputs] + [output.data_ptr()]
    return {"explicit_output": True, "nondefault_stream": True, "graph_capture_replay": True,
            "graph_changed_input_verified": True, "cuda_source_bytes": len(kernel.get_kernel_source().encode())}


def _add():
    import torch
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def add(A: T.Tensor((257,), "float32"), B: T.Tensor((257,), "float32"), O: T.Tensor((257,), "float32")):
        with T.Kernel(2, threads=128) as bx:
            for i in T.Parallel(256):
                index = bx * 256 + i
                if index < 257:
                    O[index] = A[index] + B[index]

    kernel = tilelang.compile(add, out_idx=[], execution_backend="tvm_ffi", target="cuda",
                             pass_configs={"tl.enable_fast_math": False}, compile_flags=["--fmad=false"])
    return _exercise(kernel, [torch.randn(257, device="cuda"), torch.randn(257, device="cuda")],
                     torch.empty(257, device="cuda"), lambda a, b: a + b, rtol=0, atol=0)


def _gemm(dtype):
    import torch
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def gemm(A: T.Tensor((35, 33), dtype), B: T.Tensor((33, 37), dtype), O: T.Tensor((35, 37), dtype)):
        with T.Kernel(2, 2, threads=128) as (bx, by):
            AS = T.alloc_shared((32, 32), dtype)
            BS = T.alloc_shared((32, 32), dtype)
            C = T.alloc_fragment((32, 32), "float32")
            T.clear(C)
            for block in T.Pipelined(2, num_stages=2):
                T.copy(A[bx * 32, block * 32], AS, disable_tma=True)
                T.copy(B[block * 32, by * 32], BS, disable_tma=True)
                T.gemm(AS, BS, C)
            T.copy(C, O[bx * 32, by * 32], disable_tma=True)

    kernel = tilelang.compile(gemm, out_idx=[], execution_backend="tvm_ffi", target="cuda",
                             pass_configs={"tl.enable_fast_math": False, "tl.disable_warp_specialized": True},
                             compile_flags=["--fmad=false", "--prec-div=true", "--prec-sqrt=true"])
    dtype = getattr(torch, dtype)
    return _exercise(kernel, [torch.randn(35, 33, dtype=dtype, device="cuda"), torch.randn(33, 37, dtype=dtype, device="cuda")],
                     torch.empty(35, 37, dtype=dtype, device="cuda"), lambda a, b: (a.float() @ b.float()).to(dtype))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new JSON result path (existing paths are refused)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new file; existing reports are never overwritten")
    if not args.output.parent.is_dir():
        parser.error("--output parent directory must already exist")
    report = {"python": sys.executable, "tests": {}, "versions": {}, "passed": False,
              "scope": "correctness and real launches only; no performance measurement"}
    for name in ("torch", "triton", "tilelang", "nvidia-cuda-nvcc", "nvidia-cuda-cccl"):
        try:
            report["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            report["versions"][name] = {"error": str(exc)}
    try:
        import torch
        import tilelang
        import triton

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if tilelang.__version__.split("+")[0] != "0.1.15":
            raise RuntimeError(f"Expected TileLang 0.1.15, got {tilelang.__version__}")
        report["versions"].update(torch_runtime=torch.__version__, triton_runtime=triton.__version__,
            tilelang_runtime=tilelang.__version__, cuda_runtime=torch.version.cuda, nvcc=_nvcc())
        report["device"] = {"name": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability())}
        for name, function in (("add_float32", _add), ("gemm_float16", lambda: _gemm("float16")),
                               ("gemm_bfloat16", lambda: _gemm("bfloat16"))):
            try:
                report["tests"][name] = {"passed": True, **function()}
            except Exception as exc:
                report["tests"][name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        report["passed"] = all(test["passed"] for test in report["tests"].values())
    except Exception as exc:
        report["environment_error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
