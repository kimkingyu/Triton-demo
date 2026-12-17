"""Paired steady-state FX/MLIR subgraph timing; excludes compilation and warmup."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F

from tensor_compiler import make_backend


def model(x, w):
    return F.silu(F.rms_norm(x, (x.shape[-1],), w, 1e-6)) + x


def run(target, batch, width):
    torch._dynamo.reset()
    x = torch.randn(batch, width, device="cuda", dtype=torch.float32)
    w = torch.randn(width, device="cuda", dtype=torch.float32)
    backends = {name: make_backend(backend_target=target, cuda_rmsnorm=(name == "native"))
                for name in ("dsl", "native")}
    calls = {name: torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
             for name, backend in backends.items()}
    expected = model(x, w)
    for fn in calls.values():
        torch.testing.assert_close(fn(x, w), expected, rtol=1e-5, atol=1e-6)
        for _ in range(20):
            fn(x, w)
    torch.cuda.synchronize()
    trace = {name: b.programs[-1].last_launch_trace[0]["dispatch_target"] for name, b in backends.items()}
    assert trace == {"dsl": target, "native": "cuda_rmsnorm"}, trace
    events = {name: [] for name in calls}
    wall = {name: [] for name in calls}
    for trial in range(9):
        for name in ("dsl", "native") if trial % 2 == 0 else ("native", "dsl"):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t = time.perf_counter()
            a.record()
            for _ in range(50):
                calls[name](x, w)
            b.record()
            b.synchronize()
            wall[name].append((time.perf_counter() - t) * 1e6 / 50)
            events[name].append(a.elapsed_time(b) * 1e3 / 50)
    return {"shape": [batch, width], "norm_dispatch": trace,
            "stream_interval_us": {k: median(v) for k, v in events.items()},
            "host_wall_us": {k: median(v) for k, v in wall.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=("triton", "tilelang"), default="triton")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.manual_seed(53)
    with torch.no_grad():
        report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                  "target": args.target, "dtype": "float32",
                  "scope": "full compiled RMSNorm+SiLU+residual subgraph; 9 alternating batches of 50; "
                           "stream interval can include host submission gaps; not isolated kernel latency",
                  "cases": [run(args.target, *shape) for shape in ((3, 257), (64, 1024), (128, 4096))]}
    data = json.dumps(report, indent=2)
    print(data)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
