"""纯模拟协议测试；不把人工计时记录当成 GPU 性能证据。"""

import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

_SPEC = importlib.util.spec_from_file_location("paired_measurement_cpu", Path(__file__).resolve().parents[1] / "kernel_lab" / "paired_measurement.py")
paired = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(paired)


@pytest.fixture(scope="session", autouse=True)
def require_gpu():
    # 覆盖旧 tests/conftest.py 的 GPU 要求，本文件只有 CPU 逻辑。
    yield


SETTINGS = {"blocks": 10, "initial_warmup_ms": 1.0, "refresh_warmup_ms": 0.5, "target_interval_ms": 2.0}


class FakeTimer:
    def __init__(self, *, alias=False, durations=None, calls=None, transform=None):
        self.alias = alias
        self.durations = durations or {"A": 0.1, "B": 0.2}
        self.transform = transform
        self.count = 0
        calls = calls or {"A": 2, "B": 4}
        self.metadata = {label: {"device": "cuda:0", "stream": 1234, "output_device": "cuda:0", "output_shape": [16], "output_dtype": "torch.float32", "output_numel": 16, "output_data_ptr": 4096 if label == "A" else 8192, "output_is_cuda": True, "calls_per_replay": calls[label], "graph_alias_of": "A" if alias and label == "B" else None} for label in "AB"}

    def window(self, label, replays):
        self.count += 1
        value = self.durations[label] * replays
        return self.transform(self.count, label, replays, value) if self.transform else value


@pytest.fixture
def run_fake(monkeypatch):
    def run(*, timer=None, settings=None, orders=None, deadline=None):
        timer = timer or FakeTimer()
        monkeypatch.setattr(paired, "_make_timer", lambda a, b: timer)
        return paired.measure_pair(object(), object(), settings=settings or SETTINGS, orders=orders if orders is not None else paired.make_orders(17, (settings or SETTINGS)["blocks"]), deadline=deadline)
    return run


def test_cpu_import_never_loads_torch():
    root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=root)
    code = "import sys,importlib.util; s=importlib.util.spec_from_file_location('paired_cpu','kernel_lab/paired_measurement.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules; assert 'kernel_lab.measurement' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], env=env, cwd=root, check=True)


def test_orders_are_balanced_seeded_and_do_not_touch_global_random():
    import random
    random.seed(103)
    state = random.getstate()
    orders = paired.make_orders(17)
    assert orders == paired.make_orders(17)
    assert orders.count("ABBA") == orders.count("BAAB") == 5
    assert random.getstate() == state
    assert orders != paired.make_orders(19)


@pytest.mark.parametrize("bad", [True, 1.0, "1", None])
def test_invalid_seeds(bad):
    with pytest.raises(ValueError):
        paired.make_orders(bad)


@pytest.mark.parametrize("bad", [True, 0, -1, 3, 101, 2.0, float("nan")])
def test_invalid_blocks(bad):
    with pytest.raises(ValueError):
        paired.make_orders(1, bad)


@pytest.mark.parametrize("key", ["initial_warmup_ms", "refresh_warmup_ms", "target_interval_ms"])
@pytest.mark.parametrize("bad", [True, 0, -1, float("nan"), float("inf"), "2", 10001])
def test_invalid_positive_settings(run_fake, key, bad):
    settings = {**SETTINGS, key: bad}
    with pytest.raises(ValueError):
        run_fake(settings=settings)


@pytest.mark.parametrize("bad", [None, [], ["ABBA"] * 10, ["ABAB"] * 10, ("ABBA", "BAAB") * 5])
def test_reject_missing_unbalanced_or_unregistered_orders(run_fake, bad):
    with pytest.raises(ValueError):
        paired.measure_pair(None, None, settings=SETTINGS, orders=bad)


def test_full_record_normalizes_distinct_replay_and_call_counts(run_fake):
    record = run_fake()
    assert record["execution_valid"] and record["failure"] is None
    assert record["protocol"] == "functional"
    assert paired.validate_measurement(record)
    assert len(record["samples"]) == 40
    assert record["calibration"]["A"]["replays"] != record["calibration"]["B"]["replays"]
    assert paired.summarize_pair(record)["block_ratios"] == pytest.approx([1.0] * 10)
    assert paired.control_quality(record)["quality_passed"]
    assert paired.control_quality(record["summary"])["quality_passed"]
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    for sample in record["samples"]:
        assert sample["event_ms"] >= SETTINGS["target_interval_ms"]
        assert sample["per_call_ms"] == sample["event_ms"] / (sample["replays"] * sample["calls_per_replay"])
    for warmup in record["warmup"]:
        assert warmup["elapsed_ms"] == sum(window["event_ms"] for window in warmup["windows"])
        assert warmup["elapsed_ms"] >= warmup["target_ms"]


def test_alias_shares_only_calibration_and_warms_both_labels(run_fake):
    timer = FakeTimer(alias=True, durations={"A": 0.1, "B": 0.1}, calls={"A": 2, "B": 2})
    record = run_fake(timer=timer)
    assert record["calibration"]["B"] == {"alias_of": "A", "replays": record["calibration"]["A"]["replays"], "pilots": []}
    assert [row["label"] for row in record["warmup"][:2]] == ["A", "B"]
    assert len(record["warmup"]) == 22
    assert paired.validate_measurement(record)


def test_true_ab_ratio_is_not_rejected_by_measurement(run_fake):
    record = run_fake(timer=FakeTimer(calls={"A": 2, "B": 2}))
    assert record["execution_valid"]
    assert record["summary"]["median_ratio"] == pytest.approx(0.5)
    assert not paired.control_quality(record)["quality_passed"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "oops", 0, -1])
def test_bad_gpu_observation_retains_json_safe_partial(run_fake, bad):
    timer = FakeTimer(transform=lambda count, label, replays, value: bad)
    with pytest.raises(paired.PairedMeasurementError) as caught:
        run_fake(timer=timer)
    partial = caught.value.partial
    assert partial["execution_valid"] is False
    assert partial["failure"] and partial["summary"] is None
    json.dumps(partial, allow_nan=False)
    assert partial["warmup"][0]["windows"]


def test_calibration_requires_margin_and_records_every_pilot(run_fake):
    record = run_fake()
    for label in "AB":
        pilots = record["calibration"][label]["pilots"]
        assert len(pilots) == 3
        assert pilots[0]["replays"] == 1
        target = SETTINGS["target_interval_ms"] * paired.LIMITS["calibration_margin"]
        assert pilots[0]["event_ms"] < target
        assert pilots[-1]["event_ms"] >= target


def test_replay_limit_returns_evidence_not_valid_record(run_fake):
    timer = FakeTimer(durations={"A": 1e-10, "B": 1e-10})
    with pytest.raises(paired.PairedMeasurementError, match="replay limit") as caught:
        run_fake(timer=timer, settings={**SETTINGS, "initial_warmup_ms": 1e-10})
    assert len(caught.value.partial["calibration"]["A"]["pilots"]) == 1


def test_calibration_step_limit(run_fake, monkeypatch):
    monkeypatch.setitem(paired.LIMITS, "max_calibration_steps", 1)
    with pytest.raises(paired.PairedMeasurementError, match="step limit") as caught:
        run_fake()
    assert caught.value.partial["calibration"]["A"]["replays"] is None


def test_warmup_step_limit(run_fake, monkeypatch):
    monkeypatch.setitem(paired.LIMITS, "max_warmup_steps", 1)
    with pytest.raises(paired.PairedMeasurementError, match="warmup step limit") as caught:
        run_fake()
    assert caught.value.partial["warmup"][0]["elapsed_ms"] < SETTINGS["initial_warmup_ms"]


def test_expired_deadline_retains_empty_partial(run_fake):
    with pytest.raises(paired.PairedMeasurementError, match="deadline") as caught:
        run_fake(deadline=1.0)
    assert caught.value.partial["samples"] == []
    assert caught.value.partial["warmup"] == []


def test_deadline_after_window_preserves_observation(run_fake, monkeypatch):
    clock = iter([10.0, 10.0, 10.0, 11.0, 11.0])
    monkeypatch.setattr(paired.time, "monotonic", lambda: next(clock))
    with pytest.raises(paired.PairedMeasurementError, match="deadline") as caught:
        run_fake(deadline=10.5)
    assert caught.value.partial["warmup"][0]["windows"][0]["event_ms"] > 0


def test_measured_window_below_target_is_not_silently_accepted(run_fake):
    timer = FakeTimer()
    # 2 initial x2 + 2 calibration x3 + 2 refresh = 第13个窗口是首样本。
    timer.transform = lambda count, label, replays, value: 0.01 if count == 13 else value
    with pytest.raises(paired.PairedMeasurementError, match="below target") as caught:
        run_fake(timer=timer)
    assert caught.value.partial["samples"][0]["event_ms"] == 0.01
    assert caught.value.partial["samples"][0]["per_call_ms"] > 0


@pytest.mark.parametrize("mutation", [
    lambda r: r["samples"][0].update(per_call_ms=99),
    lambda r: r["samples"][0].update(replays=1),
    lambda r: r["samples"][0].update(calls_per_replay=1),
    lambda r: r["samples"][0].update(event_ms=0.01),
    lambda r: r["samples"][0].update(label="B" if r["samples"][0]["label"] == "A" else "A"),
    lambda r: r["samples"][0].update(position=3),
    lambda r: r["samples"].reverse(),
    lambda r: r["samples"].pop(),
    lambda r: r["summary"].update(median_ratio=99),
    lambda r: r["summary"]["blocks"][0].update(a_median_ms=99),
    lambda r: r["settings"].update(target_interval_ms=8),
    lambda r: r["settings"].update(blocks=8),
    lambda r: r["calibration"]["A"].update(replays=1),
    lambda r: r["calibration"]["A"]["pilots"][0].update(replays=2),
    lambda r: r["calibration"]["A"]["pilots"][-1].update(event_ms=0.2),
    lambda r: r["warmup"][0].update(elapsed_ms=99),
    lambda r: r["warmup"][0]["windows"][0].update(replays=2),
    lambda r: r["warmup"].reverse(),
    lambda r: r["captures"]["A"].update(output_device="cpu"),
    lambda r: r["captures"]["A"].update(output_numel=17),
    lambda r: r["captures"]["B"].update(stream=22),
    lambda r: r.update(protocol="default"),
    lambda r: r.update(execution_valid=False),
])
def test_audit_rejects_tampering(run_fake, mutation):
    record = copy.deepcopy(run_fake())
    mutation(record)
    with pytest.raises(ValueError):
        paired.validate_measurement(record)


def test_summarize_does_not_trust_saved_summary(run_fake):
    record = run_fake()
    record["summary"]["median_ratio"] = 999
    assert paired.summarize_pair(record)["median_ratio"] == pytest.approx(1)
    with pytest.raises(ValueError, match="summary"):
        paired.control_quality(record)


def test_control_summary_arithmetic_is_validated(run_fake):
    summary = run_fake()["summary"]
    summary["block_ratios"][0] = 9.0
    with pytest.raises(ValueError):
        paired.control_quality(summary)


def test_quality_boundary_ninety_percent_is_inclusive(run_fake):
    summary = run_fake()["summary"]
    summary["blocks"][0].update(a_median_ms=0.06, b_median_ms=0.05, ratio_a_over_b=1.2)
    summary["block_ratios"][0] = 1.2
    summary["max_ratio"] = 1.2
    quality = paired.control_quality(summary)
    assert quality["quality_passed"] and quality["fraction_in_range"] == 0.9


def test_fixed_settings_have_exact_protocol_names(run_fake):
    assert paired.DEFAULT_SETTINGS == {"blocks": 10, "initial_warmup_ms": 200.0, "refresh_warmup_ms": 20.0, "target_interval_ms": 2.0}
    assert paired.EXTENDED_SETTINGS == {"blocks": 10, "initial_warmup_ms": 500.0, "refresh_warmup_ms": 50.0, "target_interval_ms": 10.0}
    assert run_fake(settings=paired.DEFAULT_SETTINGS)["protocol"] == "default"
    assert run_fake(settings=paired.EXTENDED_SETTINGS)["protocol"] == "extended"


@pytest.mark.parametrize("bad", [True, 0, float("nan"), float("inf")])
def test_deadline_rejects_nonpositive_or_nonfinite(run_fake, bad):
    with pytest.raises(ValueError):
        run_fake(deadline=bad)


def test_calibration_confirmation_detects_fast_followup(run_fake):
    timer = FakeTimer(transform=lambda count, label, replays, value: 0.2 if count == 7 else value)
    record = run_fake(timer=timer)
    pilots = record["calibration"]["A"]["pilots"]
    assert len(pilots) == 5
    assert pilots[1]["replays"] == pilots[2]["replays"]
    target = SETTINGS["target_interval_ms"] * paired.LIMITS["calibration_margin"]
    assert pilots[1]["event_ms"] >= target and pilots[2]["event_ms"] < target
    assert pilots[-1]["replays"] == pilots[-2]["replays"] > pilots[1]["replays"]
    assert paired.validate_measurement(record)


@pytest.mark.parametrize("mutation", [
    lambda r: r["summary"]["blocks"][1].update(block=True),
    lambda r: r.update(untrusted_extra=float("nan")),
    lambda r: r["samples"][0].update(per_call_ms=0),
    lambda r: r["samples"][0].update(replays=True),
    lambda r: r["calibration"]["A"]["pilots"].pop(),
    lambda r: r["captures"]["A"].update(output_data_ptr=0),
    lambda r: r["captures"]["A"].update(output_is_cuda=False),
])
def test_strict_json_and_remaining_arithmetic_edges(run_fake, mutation):
    record = run_fake()
    mutation(record)
    with pytest.raises(ValueError):
        paired.validate_measurement(record)


def test_extreme_integer_rejected_as_value_error(run_fake):
    with pytest.raises(ValueError, match="finite and positive"):
        run_fake(settings={**SETTINGS, "target_interval_ms": 10**1000})


@pytest.mark.parametrize("key,bad", [("min_fraction", 1.1), ("min_fraction", True), ("median_low", 2), ("block_low", 2), ("median_high", float("nan"))])
def test_quality_rejects_invalid_thresholds(run_fake, key, bad):
    with pytest.raises(ValueError):
        paired.control_quality(run_fake(), {**paired.DEFAULT_THRESHOLDS, key: bad})
