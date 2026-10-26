"""短 GPU 功能测试；缩短热身且不以 A/A 当下稳定性作 pytest 门槛。"""

import json

import pytest
import torch

from kernel_lab.measurement import CapturedCall, capture_callable
from kernel_lab.paired_measurement import PairedMeasurementError, control_quality, make_orders, measure_pair, validate_measurement


FUNCTIONAL_SETTINGS = {"blocks": 2, "initial_warmup_ms": 20.0, "refresh_warmup_ms": 5.0, "target_interval_ms": 1.0}


@pytest.mark.parametrize("alias", [True, False])
def test_real_capture_nondefault_stream_replay_and_normalization(alias):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    calls = {"A": 0, "B": 0}
    with torch.cuda.device(device), torch.cuda.stream(stream):
        x = torch.arange(4096, device=device, dtype=torch.float32)
        y = torch.ones_like(x)

        def operation(label):
            calls[label] += 1
            return x + y

        a = capture_callable(lambda: operation("A"), calls_per_replay=2, warmup=2)
        b = a if alias else capture_callable(lambda: operation("B"), calls_per_replay=3, warmup=2)
        calls_before = dict(calls)
        x.add_(3)
        a.graph.replay()
        b.graph.replay()
        stream.synchronize()
        torch.testing.assert_close(a.output, x + y, rtol=0, atol=0)
        torch.testing.assert_close(b.output, x + y, rtol=0, atol=0)
        try:
            record = measure_pair(a, b, settings=FUNCTIONAL_SETTINGS, orders=make_orders(2025, blocks=2))
        except PairedMeasurementError as exc:
            # 不以繁忙机器的窗口稳定性作功能测试通过条件；失败必须如实留证。
            assert str(exc) == "measured event interval below target"
            record = exc.partial
            assert record["execution_valid"] is False and record["summary"] is None
            assert record["failure"]["message"] == str(exc)
            assert 1 <= len(record["samples"]) <= 8
            assert record["samples"][-1]["event_ms"] < FUNCTIONAL_SETTINGS["target_interval_ms"]
            with pytest.raises(ValueError, match="not valid"):
                validate_measurement(record)
        else:
            assert record["execution_valid"] and validate_measurement(record)
            assert len(record["samples"]) == 8
        assert calls == calls_before
        assert record["protocol"] == "functional"
        assert record["captures"]["A"]["stream"] == stream.cuda_stream
        assert record["captures"]["B"]["stream"] == stream.cuda_stream
        assert record["captures"]["A"]["output_device"] == str(device)
        assert record["captures"]["B"]["graph_alias_of"] == ("A" if alias else None)
        for row in record["samples"]:
            calls_per_replay = a.calls_per_replay if row["label"] == "A" else b.calls_per_replay
            assert row["calls_per_replay"] == calls_per_replay
            assert row["per_call_ms"] == row["event_ms"] / (row["replays"] * calls_per_replay)
            assert row["event_ms"] > 0
            if record["execution_valid"]:
                assert row["event_ms"] >= FUNCTIONAL_SETTINGS["target_interval_ms"]
        # 检查质量结果有清晰字段，不要求繁忙机器的性能稳定性达标。
        if record["execution_valid"]:
            quality = control_quality(record)
            assert isinstance(quality["quality_passed"], bool)
        json.dumps(record, allow_nan=False)
    torch.cuda.current_stream(device).wait_stream(stream)


def test_gpu_path_rejects_false_output_provenance():
    graph = torch.cuda.CUDAGraph()
    malformed = CapturedCall(graph=graph, output=torch.ones(1), calls_per_replay=1)
    from kernel_lab.paired_measurement import PairedMeasurementError
    with pytest.raises(PairedMeasurementError, match="CUDA Tensor") as caught:
        measure_pair(malformed, malformed, settings=FUNCTIONAL_SETTINGS, orders=make_orders(2, blocks=2))
    assert not caught.value.partial["execution_valid"]
    assert caught.value.partial["samples"] == []


def test_gpu_alias_rejects_different_call_denominators():
    x = torch.ones(1024, device="cuda")
    a = capture_callable(lambda: x + 1, calls_per_replay=2, warmup=1)
    b = CapturedCall(graph=a.graph, output=a.output, calls_per_replay=3)
    from kernel_lab.paired_measurement import PairedMeasurementError
    with pytest.raises(PairedMeasurementError, match="inconsistent calls_per_replay") as caught:
        measure_pair(a, b, settings=FUNCTIONAL_SETTINGS, orders=make_orders(2, blocks=2))
    assert caught.value.partial["samples"] == []
