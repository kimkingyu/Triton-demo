"""Driver boundaries: no GPU is needed to test gate and process supervision."""

import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from tools import deepening_benchmark as runner


@pytest.fixture(scope="session", autouse=True)
def require_gpu():
    # These tests intentionally exercise only standard-library paths.
    yield


def _flags_fixture():
    spec = {"id": "fixture", "methods": {"a": {}, "b": {}},
            "controls": {"aa": {}}, "comparisons": {"ab": {}}}
    method = {"status": "ok", "numeric_before": {"passed": True}, "numeric_after": {"passed": True},
              "captured_numeric_before": {"passed": True}, "captured_numeric_after": {"passed": True}}
    record = {"spec": spec, "methods": {"a": copy.deepcopy(method), "b": copy.deepcopy(method)},
              "controls": {"aa": {"execution_passed": True, "quality": {"quality_passed": True}}},
              "comparisons": {"ab": {"execution_passed": True}}}
    return {"completed": True, "cases": [record]}, {"cases": [spec]}


def test_report_flags_separate_execution_and_quality():
    report, protocol = _flags_fixture()
    runner._report_flags(report, protocol)
    assert report["execution_passed"] and report["quality_passed"]
    report["cases"][0]["controls"]["aa"]["quality"]["quality_passed"] = False
    runner._report_flags(report, protocol)
    assert report["execution_passed"] and not report["quality_passed"]


@pytest.mark.parametrize("damage", ["numeric", "missing_group", "incomplete", "invalid_timer"])
def test_report_cannot_promote_incomplete_or_incorrect_data(damage):
    report, protocol = _flags_fixture()
    if damage == "numeric":
        report["cases"][0]["methods"]["b"]["numeric_after"]["passed"] = False
    elif damage == "missing_group":
        report["cases"][0]["comparisons"].clear()
    elif damage == "incomplete":
        report["completed"] = False
    else:
        report["cases"][0]["controls"]["aa"]["execution_passed"] = False
    runner._report_flags(report, protocol)
    assert not report["execution_passed"] and not report["quality_passed"]


def test_schedule_missing_gate_fails_before_cuda(monkeypatch):
    monkeypatch.setattr(runner, "gpu_preflight", lambda: pytest.fail("must not start CUDA before gate validation"))
    with pytest.raises(ValueError, match="requires --gate"):
        runner.run_parent("schedule")


def test_base_cannot_select_previous_results(monkeypatch):
    monkeypatch.setattr(runner, "gpu_preflight", lambda: pytest.fail("must not start CUDA"))
    with pytest.raises(ValueError, match="earlier favorable"):
        runner.run_parent("stability", "base", previous=Path("not-used"))


def test_expired_budget_is_explicit(monkeypatch):
    monkeypatch.setattr(runner.time, "monotonic", lambda: 20.0)
    with pytest.raises(runner.BudgetExceeded):
        runner._deadline(20.0)


@pytest.mark.parametrize("force_kill", [False, True])
def test_timeout_only_terminates_owned_process_group(monkeypatch, force_kill):
    signals = []
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: signals.append((pid, sig)))

    class Child:
        pid = 123456
        calls = 0

        def poll(self):
            return None

        def wait(self, timeout):
            self.calls += 1
            if force_kill and self.calls == 1:
                raise subprocess.TimeoutExpired("owned-child", timeout)
            return -15

    child = Child()
    runner._stop_owned_group(child)
    assert signals == [(child.pid, signal.SIGTERM)] + ([(child.pid, signal.SIGKILL)] if force_kill else [])


def test_summary_lists_only_reports_actually_present(monkeypatch):
    monkeypatch.setattr(runner.contract, "summarize_reports", lambda reports, protocol: {"completed": False})
    assert runner._summary([{"run": 1}], {}) == {"completed": False, "reports": ["worker_1.json"]}


@pytest.mark.parametrize("mode,count", [("stability", 4), ("schedule", 10)])
def test_describe_is_standard_library_only_and_does_not_run_gpu(mode, count):
    root = Path(__file__).resolve().parents[1]
    script = (
        "import sys,json; from tools.deepening_benchmark import main; "
        f"main(['--mode','{mode}','--describe']); "
        "assert not any(n in sys.modules for n in ('torch','triton','tilelang'))"
    )
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-S", "-c", script], cwd=root, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert len(report["cases"]) == count and "no GPU experiment" in report["scope"]


    def _capture_protocol(target=2.0):
        return {"settings": {"target_interval_ms": target},
                "capture_policy": {"choices": [16, 64, 256, 1024, 4096], "pilots_per_choice": 2,
                                   "target_multiplier": 2.0, "min_single_graph_ms": 0.5}}


    def test_capture_calibration_selects_first_duration_satisfying_batch(monkeypatch):
        from types import SimpleNamespace

        tried = []
        def capture(call, count):
            tried.append(count)
            return SimpleNamespace(calls_per_replay=count)
        monkeypatch.setattr(runner, "_capture_call", capture)
        monkeypatch.setattr(runner, "_single_replay_ms", lambda c, torch: 0.1 if c.calls_per_replay == 16 else 4.2)
        result, record = runner.capture_for_timing(lambda: None, None, _capture_protocol(), float("inf"))
        assert tried == [16, 64]
        assert result.calls_per_replay == record["calls_per_graph"] == 64
        assert record["status"] == "target_met" and record["single_graph_floor_passed"]
        assert len(record["attempts"]) == 2 and all(len(x["single_replay_ms"]) == 2 for x in record["attempts"])


    def test_capture_calibration_records_capped_length_not_false_target(monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr(runner, "_capture_call", lambda call, count: SimpleNamespace(calls_per_replay=count))
        monkeypatch.setattr(runner, "_single_replay_ms", lambda c, torch: 1.0)
        result, record = runner.capture_for_timing(lambda: None, None, _capture_protocol(10.0), float("inf"))
        assert result.calls_per_replay == 4096 and record["status"] == "max_calls"
        assert record["single_graph_floor_passed"] and len(record["attempts"]) == 5


    def test_capture_calibration_floor_failure_keeps_all_observations(monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr(runner, "_capture_call", lambda call, count: SimpleNamespace(calls_per_replay=count))
        monkeypatch.setattr(runner, "_single_replay_ms", lambda c, torch: 0.1)
        with pytest.raises(runner.CaptureCalibrationError) as raised:
            runner.capture_for_timing(lambda: None, None, _capture_protocol(), float("inf"))
        partial = raised.value.partial
        assert len(partial["attempts"]) == 5 and partial["status"] == "failed"
        assert not partial["single_graph_floor_passed"] and partial["error"]
