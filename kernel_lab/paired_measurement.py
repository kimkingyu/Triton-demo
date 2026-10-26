"""配对 CUDA Graph event 计时；纯审计路径不导入 Torch。

比值方向始终为 A/B，质量门槛仅适用于调用方明确指定的 A/A 控制。
"""

import json
import math
import random
import statistics
import time


DEFAULT_SETTINGS = {"blocks": 10, "initial_warmup_ms": 200.0, "refresh_warmup_ms": 20.0, "target_interval_ms": 2.0}
EXTENDED_SETTINGS = {"blocks": 10, "initial_warmup_ms": 500.0, "refresh_warmup_ms": 50.0, "target_interval_ms": 10.0}
DEFAULT_THRESHOLDS = {"median_low": 0.95, "median_high": 1.05, "block_low": 0.90, "block_high": 1.10, "min_fraction": 0.90}
LIMITS = {"max_replays": 4096, "max_calibration_steps": 16, "max_warmup_steps": 2048, "max_blocks": 100, "max_wall_seconds": 120.0, "calibration_margin": 2.0}


class PairedMeasurementError(RuntimeError):
    """失败仍保留 JSON 安全的实际观测，不把部分执行标为有效。"""

    def __init__(self, message, partial):
        super().__init__(message)
        self.partial = partial


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _positive(value, name):
    if not _finite_number(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _integer(value, name, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in 1..{maximum}")
    return value


def _settings(settings):
    if not isinstance(settings, dict) or set(settings) != set(DEFAULT_SETTINGS):
        raise ValueError("settings must contain exactly the four protocol fields")
    result = dict(settings)
    blocks = _integer(result["blocks"], "blocks", LIMITS["max_blocks"])
    if blocks % 2:
        raise ValueError("blocks must be even for balanced ABBA/BAAB")
    for key in ("initial_warmup_ms", "refresh_warmup_ms", "target_interval_ms"):
        _positive(result[key], key)
        if result[key] > 10000:
            raise ValueError(f"{key} exceeds 10000 ms safety limit")
    return result


def make_orders(seed, blocks=10):
    """先固定顺序，再开始任何 GPU 预热；不改全局随机状态。"""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    _integer(blocks, "blocks", LIMITS["max_blocks"])
    if blocks % 2:
        raise ValueError("blocks must be even")
    result = ["ABBA"] * (blocks // 2) + ["BAAB"] * (blocks // 2)
    random.Random(seed).shuffle(result)
    return result


def _orders(orders, blocks):
    if not isinstance(orders, list) or len(orders) != blocks or any(order not in ("ABBA", "BAAB") for order in orders):
        raise ValueError("orders must be a complete preregistered ABBA/BAAB list")
    if orders.count("ABBA") != blocks // 2 or orders.count("BAAB") != blocks // 2:
        raise ValueError("orders must be balanced")
    return list(orders)


def _protocol(settings):
    if settings == DEFAULT_SETTINGS:
        return "default"
    if settings == EXTENDED_SETTINGS:
        return "extended"
    return "functional"


class _CudaTimer:
    def __init__(self, a, b):
        # 仅 GPU 执行路径加载 Torch 和已有捕获类型；旧 API 保持不变。
        import torch
        from kernel_lab.measurement import CapturedCall

        self.torch = torch
        self.captured = {"A": a, "B": b}
        for label, captured in self.captured.items():
            if not isinstance(captured, CapturedCall):
                raise ValueError(f"{label} must be CapturedCall")
            output = captured.output
            if not isinstance(output, torch.Tensor) or not output.is_cuda or output.numel() == 0 or output.requires_grad:
                raise ValueError(f"{label} output must be nonempty inference CUDA Tensor")
            if not isinstance(captured.graph, torch.cuda.CUDAGraph):
                raise ValueError(f"{label} graph must be CUDA CUDAGraph")
            _integer(captured.calls_per_replay, "calls_per_replay", LIMITS["max_replays"])
        if a.output.device != b.output.device:
            raise ValueError("captures must share one output device")
        self.alias = a.graph is b.graph
        if self.alias and a.calls_per_replay != b.calls_per_replay:
            raise ValueError("aliased graph cannot have inconsistent calls_per_replay")
        self.device = a.output.device
        self.stream = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.start = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)
        self.metadata = {}
        for label, captured in self.captured.items():
            output = captured.output
            self.metadata[label] = {"device": str(output.device), "stream": int(self.stream.cuda_stream), "output_device": str(output.device), "output_shape": list(output.shape), "output_dtype": str(output.dtype), "output_numel": output.numel(), "output_data_ptr": output.data_ptr(), "output_is_cuda": True, "calls_per_replay": captured.calls_per_replay, "graph_alias_of": "A" if label == "B" and self.alias else None}

    def window(self, label, replays):
        with self.torch.cuda.device(self.device), self.torch.cuda.stream(self.stream):
            self.start.record(self.stream)
            for _ in range(replays):
                self.captured[label].graph.replay()
            self.end.record(self.stream)
            self.end.synchronize()
            return self.start.elapsed_time(self.end)


def _make_timer(a, b):
    return _CudaTimer(a, b)


def _safe_observation(value):
    if not _finite_number(value):
        return repr(value)
    return value


def _next_replays(replays, elapsed, target):
    return max(replays + 1, math.ceil(replays * target * LIMITS["calibration_margin"] / elapsed))


def measure_pair(captured_a, captured_b, *, settings=None, orders=None, deadline=None):
    """deadline 是绝对 monotonic 秒；调用方须先用 seed 生成 orders。

    每个窗口重用预先创建的 events；窗口内仅 replay，不创建输出或查询遥测。
    """
    settings = _settings(DEFAULT_SETTINGS if settings is None else settings)
    orders = _orders(orders, settings["blocks"])
    if deadline is not None:
        _positive(deadline, "deadline")
    start = time.monotonic()
    stop = min(start + LIMITS["max_wall_seconds"], deadline) if deadline is not None else start + LIMITS["max_wall_seconds"]
    record = {"schema_version": 1, "protocol": _protocol(settings), "settings": settings, "limits": dict(LIMITS), "orders": orders, "captures": {}, "calibration": {}, "warmup": [], "samples": [], "execution_valid": False, "failure": None, "summary": None}

    def check_deadline():
        if time.monotonic() >= stop:
            raise RuntimeError("monotonic deadline exceeded")

    def observe(label, replays, destination, **fields):
        check_deadline()
        _integer(replays, "replays", LIMITS["max_replays"])
        elapsed = timer.window(label, replays)
        row = {"label": label, "event_ms": _safe_observation(elapsed), "replays": replays, **fields}
        destination.append(row)
        _positive(elapsed, "event_ms")
        check_deadline()
        return elapsed, row

    def warm(label, phase, block, replays):
        target = settings["initial_warmup_ms" if phase == "initial" else "refresh_warmup_ms"]
        row = {"phase": phase, "block": block, "label": label, "target_ms": target, "elapsed_ms": 0.0, "windows": []}
        record["warmup"].append(row)
        count = replays
        for _ in range(LIMITS["max_warmup_steps"]):
            elapsed, _ = observe(label, count, row["windows"])
            row["elapsed_ms"] += elapsed
            if row["elapsed_ms"] >= target:
                return
            if phase == "initial":
                count = min(LIMITS["max_replays"], max(1, math.ceil(count * min(5.0, target - row["elapsed_ms"]) / elapsed)))
        raise RuntimeError("warmup step limit reached before GPU event duration target")

    try:
        check_deadline()
        timer = _make_timer(captured_a, captured_b)
        record["captures"] = timer.metadata
        for label in "AB":
            warm(label, "initial", None, 1)
        for label in "AB":
            if label == "B" and timer.alias:
                source = record["calibration"]["A"]
                record["calibration"][label] = {"alias_of": "A", "replays": source["replays"], "pilots": []}
                continue
            calibration = {"alias_of": None, "replays": None, "pilots": []}
            record["calibration"][label] = calibration
            replays = 1
            confirmed = False
            for step in range(LIMITS["max_calibration_steps"]):
                elapsed, _ = observe(label, replays, calibration["pilots"], step=step)
                if elapsed >= settings["target_interval_ms"] * LIMITS["calibration_margin"]:
                    if confirmed:
                        calibration["replays"] = replays
                        break
                    confirmed = True
                    continue
                confirmed = False
                replays = _next_replays(replays, elapsed, settings["target_interval_ms"])
                if replays > LIMITS["max_replays"]:
                    raise RuntimeError("calibration replay limit reached before interval target")
            if calibration["replays"] is None:
                raise RuntimeError("calibration step limit reached before interval target")
        for block, order in enumerate(orders):
            for label in "AB":
                warm(label, "refresh", block, record["calibration"][label]["replays"])
            for position, label in enumerate(order):
                replays = record["calibration"][label]["replays"]
                calls = record["captures"][label]["calls_per_replay"]
                elapsed, row = observe(label, replays, record["samples"], block=block, position=position, calls_per_replay=calls)
                row["per_call_ms"] = elapsed / (replays * calls)
                if elapsed < settings["target_interval_ms"]:
                    raise RuntimeError("measured event interval below target")
        record["execution_valid"] = True
        record["wall_elapsed_s"] = time.monotonic() - start
        check_deadline()
        record["summary"] = summarize_pair(record)
        validate_measurement(record)
        return record
    except Exception as exc:
        record["execution_valid"] = False
        record["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        record["wall_elapsed_s"] = time.monotonic() - start
        raise PairedMeasurementError(str(exc), record) from exc


def _equal(actual, expected, name):
    if not _finite_number(actual) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError(f"{name} arithmetic mismatch")


def _window(row, label):
    if row.get("label") != label:
        raise ValueError("window label mismatch")
    _integer(row.get("replays"), "replays", LIMITS["max_replays"])
    _positive(row.get("event_ms"), "event_ms")


def _validate_core(record):
    if not isinstance(record, dict) or record.get("schema_version") != 1 or isinstance(record.get("schema_version"), bool):
        raise ValueError("unsupported measurement schema")
    settings = _settings(record.get("settings"))
    orders = _orders(record.get("orders"), settings["blocks"])
    if record.get("protocol") != _protocol(settings) or record.get("limits") != LIMITS:
        raise ValueError("protocol/settings/limits mismatch")
    if record.get("execution_valid") is not True or record.get("failure") is not None:
        raise ValueError("measurement execution is not valid")
    _positive(record.get("wall_elapsed_s"), "wall_elapsed_s")
    if record["wall_elapsed_s"] > LIMITS["max_wall_seconds"]:
        raise ValueError("wall duration exceeds hard limit")
    captures = record.get("captures", {})
    calibrations = record.get("calibration", {})
    if set(captures) != set("AB") or set(calibrations) != set("AB"):
        raise ValueError("missing capture/calibration")
    for label in "AB":
        capture = captures[label]
        device = capture.get("device")
        if not isinstance(device, str) or not device.startswith("cuda:") or not device[5:].isdigit() or capture.get("output_device") != device or capture.get("output_is_cuda") is not True:
            raise ValueError("invalid output device provenance")
        if capture.get("device") != captures["A"].get("device") or capture.get("stream") != captures["A"].get("stream"):
            raise ValueError("capture device/stream mismatch")
        if isinstance(capture.get("stream"), bool) or not isinstance(capture.get("stream"), int) or capture["stream"] < 0:
            raise ValueError("invalid stream provenance")
        _integer(capture.get("calls_per_replay"), "calls_per_replay", LIMITS["max_replays"])
        _integer(capture.get("output_numel"), "output_numel", 2**63 - 1)
        _integer(capture.get("output_data_ptr"), "output_data_ptr", 2**64 - 1)
        shape = capture.get("output_shape")
        if not isinstance(shape, list) or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in shape) or math.prod(shape) != capture["output_numel"]:
            raise ValueError("output shape/numel mismatch")
        if not isinstance(capture.get("output_dtype"), str) or not capture["output_dtype"].startswith("torch."):
            raise ValueError("invalid output dtype provenance")
        alias = capture.get("graph_alias_of")
        if alias not in (None, "A") or (label == "A" and alias is not None):
            raise ValueError("invalid graph alias")
        calibration = calibrations[label]
        _integer(calibration.get("replays"), "calibrated replays", LIMITS["max_replays"])
        if alias:
            if capture["calls_per_replay"] != captures["A"]["calls_per_replay"] or calibration != {"alias_of": "A", "replays": calibrations["A"]["replays"], "pilots": []}:
                raise ValueError("aliased calibration mismatch")
            continue
        pilots = calibration.get("pilots")
        if calibration.get("alias_of") is not None or not isinstance(pilots, list) or not 1 <= len(pilots) <= LIMITS["max_calibration_steps"]:
            raise ValueError("invalid calibration pilots")
        expected = 1
        confirmed = False
        for step, pilot in enumerate(pilots):
            _window(pilot, label)
            if pilot.get("step") != step or isinstance(pilot.get("step"), bool) or pilot["replays"] != expected:
                raise ValueError("calibration progression mismatch")
            passed = pilot["event_ms"] >= settings["target_interval_ms"] * LIMITS["calibration_margin"]
            done = passed and confirmed
            if done != (step == len(pilots) - 1):
                raise ValueError("calibration target/confirmation/termination mismatch")
            confirmed = passed
            expected = pilot["replays"] if passed else _next_replays(pilot["replays"], pilot["event_ms"], settings["target_interval_ms"])
        if calibration["replays"] != pilots[-1]["replays"]:
            raise ValueError("calibration final replay mismatch")
    expected_warmups = [("initial", None, label) for label in "AB"] + [("refresh", block, label) for block in range(settings["blocks"]) for label in "AB"]
    warmups = record.get("warmup")
    if not isinstance(warmups, list) or len(warmups) != len(expected_warmups):
        raise ValueError("warmup count mismatch")
    for warmup, (phase, block, label) in zip(warmups, expected_warmups):
        if (warmup.get("phase"), warmup.get("block"), warmup.get("label")) != (phase, block, label) or isinstance(warmup.get("block"), bool):
            raise ValueError("warmup order mismatch")
        target = settings["initial_warmup_ms" if phase == "initial" else "refresh_warmup_ms"]
        _equal(warmup.get("target_ms"), target, "warmup target")
        windows = warmup.get("windows")
        if not isinstance(windows, list) or not 1 <= len(windows) <= LIMITS["max_warmup_steps"]:
            raise ValueError("warmup step count mismatch")
        total = 0.0
        count = 1 if phase == "initial" else calibrations[label]["replays"]
        for index, window in enumerate(windows):
            _window(window, label)
            if window["replays"] != count or total >= target:
                raise ValueError("warmup replay progression/termination mismatch")
            total += window["event_ms"]
            if phase == "initial" and total < target:
                count = min(LIMITS["max_replays"], max(1, math.ceil(count * min(5.0, target - total) / window["event_ms"])))
        _equal(warmup.get("elapsed_ms"), total, "warmup total")
        if total < target:
            raise ValueError("warmup duration below target")
    samples = record.get("samples")
    if not isinstance(samples, list) or len(samples) != settings["blocks"] * 4:
        raise ValueError("sample count mismatch")
    for index, sample in enumerate(samples):
        block, position = divmod(index, 4)
        label = orders[block][position]
        _window(sample, label)
        if sample.get("block") != block or sample.get("position") != position or isinstance(sample.get("block"), bool) or isinstance(sample.get("position"), bool):
            raise ValueError("sample block/position/order mismatch")
        if sample["replays"] != calibrations[label]["replays"] or sample.get("calls_per_replay") != captures[label]["calls_per_replay"] or isinstance(sample.get("calls_per_replay"), bool):
            raise ValueError("sample denominator mismatch")
        if sample["event_ms"] < settings["target_interval_ms"]:
            raise ValueError("sample interval below target")
        _positive(sample.get("per_call_ms"), "per_call_ms")
        _equal(sample.get("per_call_ms"), sample["event_ms"] / (sample["replays"] * sample["calls_per_replay"]), "per_call_ms")
    return settings


def _summarize(record):
    blocks = []
    for block, order in enumerate(record["orders"]):
        samples = record["samples"][block * 4:block * 4 + 4]
        a = statistics.median(row["per_call_ms"] for row in samples if row["label"] == "A")
        b = statistics.median(row["per_call_ms"] for row in samples if row["label"] == "B")
        ratio = _positive(a / b, "block ratio")
        blocks.append({"block": block, "order": order, "a_median_ms": a, "b_median_ms": b, "ratio_a_over_b": ratio})
    ratios = [block["ratio_a_over_b"] for block in blocks]
    return {"block_count": len(blocks), "sample_count": len(record["samples"]), "blocks": blocks, "block_ratios": ratios, "median_ratio": statistics.median(ratios), "min_ratio": min(ratios), "max_ratio": max(ratios), "ratio_direction": "A/B", "aggregation_unit": "block", "execution_valid": True}


def summarize_pair(measurement):
    """按完整块汇总；已有 summary 不参与运算。"""
    _validate_core(measurement)
    return _summarize(measurement)


def validate_measurement(measurement):
    """重算原始窗口、校准、热身及所有汇总；不能认证外部证据的真实性。"""
    try:
        json.dumps(measurement, allow_nan=False)
        _validate_core(measurement)
        if json.dumps(measurement.get("summary"), sort_keys=True, allow_nan=False) != json.dumps(_summarize(measurement), sort_keys=True, allow_nan=False):
            raise ValueError("saved summary mismatch")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed measurement: {exc}") from exc
    return True


def control_quality(measurement, thresholds=None):
    """工程 A/A 门槛，不是统计显著性；不要用于真实 A/B 正确性判定。"""
    thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)
    if set(thresholds) != set(DEFAULT_THRESHOLDS):
        raise ValueError("invalid quality thresholds")
    for key, value in thresholds.items():
        _positive(value, key)
    if thresholds["median_low"] > thresholds["median_high"] or thresholds["block_low"] > thresholds["block_high"] or thresholds["min_fraction"] > 1:
        raise ValueError("invalid quality threshold intervals")
    if "samples" in measurement:
        validate_measurement(measurement)
        summary = _summarize(measurement)
    else:
        summary = measurement
        ratios = summary.get("block_ratios")
        if not isinstance(ratios, list) or not ratios:
            raise ValueError("summary requires block ratios")
        for ratio in ratios:
            _positive(ratio, "block ratio")
        if summary.get("execution_valid") is not True or summary.get("aggregation_unit") != "block" or summary.get("ratio_direction") != "A/B":
            raise ValueError("invalid summary execution/aggregation")
        if summary.get("block_count") != len(ratios) or summary.get("sample_count") != 4 * len(ratios):
            raise ValueError("summary counts mismatch")
        for key, expected in (("median_ratio", statistics.median(ratios)), ("min_ratio", min(ratios)), ("max_ratio", max(ratios))):
            _equal(summary.get(key), expected, key)
        blocks = summary.get("blocks")
        if not isinstance(blocks, list) or len(blocks) != len(ratios):
            raise ValueError("summary block count mismatch")
        for index, (block, ratio) in enumerate(zip(blocks, ratios)):
            if block.get("block") != index or block.get("order") not in ("ABBA", "BAAB"):
                raise ValueError("summary block order mismatch")
            _positive(block.get("a_median_ms"), "a_median_ms")
            _positive(block.get("b_median_ms"), "b_median_ms")
            _equal(block.get("ratio_a_over_b"), ratio, "block ratio")
            _equal(ratio, block["a_median_ms"] / block["b_median_ms"], "block median ratio")
    ratios = summary["block_ratios"]
    median_passed = thresholds["median_low"] <= summary["median_ratio"] <= thresholds["median_high"]
    count = sum(thresholds["block_low"] <= ratio <= thresholds["block_high"] for ratio in ratios)
    fraction = count / len(ratios)
    return {"execution_valid": True, "quality_passed": median_passed and fraction >= thresholds["min_fraction"], "median_passed": median_passed, "blocks_in_range": count, "block_count": len(ratios), "fraction_in_range": fraction, "thresholds": thresholds, "purpose": "AA_engineering_control_not_statistical_significance"}
