"""CUDA Graph 重放计时工具；不把重放均摊时间当作业务端到端延迟。

参考阅读：Triton testing.do_bench_cudagraph 与 PyTorch CUDA Graph 文档。
这里保留每个样本，供本工程做轮次交错、误差校验和结果审计。
"""

from dataclasses import dataclass
import gc

import numpy as np
import torch


@dataclass
class CapturedCall:
    graph: torch.cuda.CUDAGraph
    output: torch.Tensor
    calls_per_replay: int


def capture_callable(fn, *, calls_per_replay=16, warmup=5):
    """预热后捕获多次同一调用；fn 只能返回一个非空 CUDA Tensor。"""
    if isinstance(calls_per_replay, bool) or not isinstance(calls_per_replay, int) or calls_per_replay < 1:
        raise ValueError("calls_per_replay must be a positive integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 1:
        raise ValueError("warmup must be a positive integer")
    first = fn()
    if not isinstance(first, torch.Tensor) or not first.is_cuda or first.numel() == 0:
        raise ValueError("fn must return one nonempty CUDA Tensor")
    if first.requires_grad:
        raise ValueError("this timing tool is for forward inference, not an autograd graph")
    device = first.device
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            last = fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    gc_was_enabled = gc.isenabled()
    try:
        # 避免捕获期间对象回收器触发不允许的 CUDA 资源析构。
        gc.disable()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(calls_per_replay):
                last = fn()
    finally:
        if gc_was_enabled:
            gc.enable()
    current.wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize(device)
    return CapturedCall(graph=graph, output=last, calls_per_replay=calls_per_replay)


def sample_captured(captured, *, samples=20, replay_warmup=3):
    """每个 CUDA-event 区间包围一次 graph replay，再除以捕获的调用数。"""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")
    if isinstance(replay_warmup, bool) or not isinstance(replay_warmup, int) or replay_warmup < 0:
        raise ValueError("replay_warmup must be a nonnegative integer")
    for _ in range(replay_warmup):
        captured.graph.replay()
    torch.cuda.current_stream(captured.output.device).synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(samples)]
    records = []
    for start, end in events:
        start.record()
        captured.graph.replay()
        end.record()
        end.synchronize()
        graph_ms = start.elapsed_time(end)
        per_call_ms = graph_ms / captured.calls_per_replay
        if not np.isfinite(per_call_ms) or per_call_ms <= 0:
            raise RuntimeError(f"invalid CUDA graph timing sample: {graph_ms}")
        records.append({"graph_ms": graph_ms, "per_call_ms": per_call_ms})
    return records


def summarize_samples(samples_ms):
    values = np.asarray(samples_ms, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("timing samples must be a nonempty one-dimensional list")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("all timing samples must be finite and positive")
    return {
        "sample_count": int(values.size),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }
