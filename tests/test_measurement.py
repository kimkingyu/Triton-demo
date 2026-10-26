"""测评工具本身也需要验证，尤其是统计与图重放的语义。"""

import numpy as np
import pytest
import torch

from kernel_lab import vector_add
from kernel_lab.attention_reference import dense_attention
from kernel_lab.measurement import capture_callable, sample_captured, summarize_samples
from tools.attention_benchmark import dense_formula_unchecked, sdpa_forced
from torch.nn.attention import SDPBackend


@pytest.mark.parametrize("bad", [[], [0.0], [-1.0, 2.0], [float("nan")], [float("inf")], [[1.0, 2.0]]])
def test_measurement_rejects_invalid_samples(bad):
    with pytest.raises(ValueError):
        summarize_samples(bad)


def test_measurement_statistics_and_units():
    summary = summarize_samples([0.01, 0.02, 0.03])
    assert summary["sample_count"] == 3
    assert summary["min_ms"] == 0.01 and summary["max_ms"] == 0.03
    np.testing.assert_allclose(summary["median_ms"], 0.02)
    np.testing.assert_allclose(summary["p95_ms"], 0.029)


@pytest.mark.parametrize("kwargs", [{"calls_per_replay": 0}, {"calls_per_replay": True}, {"warmup": 0}, {"warmup": 1.0}])
def test_measurement_rejects_capture_parameters(kwargs):
    with pytest.raises(ValueError):
        capture_callable(lambda: torch.ones(8, device="cuda"), **kwargs)


def test_measurement_rejects_cpu_result():
    with pytest.raises(ValueError, match="CUDA"):
        capture_callable(lambda: torch.ones(8))


def test_measurement_graph_replay_uses_new_input_without_python_callback():
    x = torch.randn(513, device="cuda")
    y = torch.randn_like(x)
    calls = {"count": 0}

    def operation():
        calls["count"] += 1
        return vector_add(x, y)

    captured = capture_callable(operation, calls_per_replay=4, warmup=2)
    assert calls["count"] == 1 + 2 + 4
    torch.testing.assert_close(captured.output, x + y, rtol=0, atol=0)
    x.add_(0.25)
    captured.graph.replay()
    torch.cuda.synchronize()
    assert calls["count"] == 7
    torch.testing.assert_close(captured.output, x + y, rtol=0, atol=0)
    samples = sample_captured(captured, samples=5, replay_warmup=1)
    assert len(samples) == 5 and calls["count"] == 7
    for record in samples:
        assert record["graph_ms"] > 0
        assert record["per_call_ms"] == record["graph_ms"] / 4


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_measurement_capture_safe_dense_and_forced_math(dtype, causal):
    q, k, v = (torch.randn((1, 2, 17, 32), device="cuda", dtype=dtype) for _ in range(3))
    reference = dense_attention(q, k, v, causal=causal)
    tol = {"rtol": 2e-3, "atol": 2e-3} if dtype == torch.float16 else {"rtol": 2e-2, "atol": 2e-2}
    for fn in (
        lambda: dense_formula_unchecked(q, k, v, causal=causal),
        lambda: sdpa_forced(q, k, v, causal=causal, backend=SDPBackend.MATH),
    ):
        with torch.inference_mode():
            captured = capture_callable(fn, calls_per_replay=2, warmup=2)
        torch.testing.assert_close(captured.output, reference, **tol)


def test_measurement_query_configurations_unchanged():
    from kernel_lab.attention_experiments import get_attention_configs

    configs = get_attention_configs("query")
    assert [config.name for config in configs] == ["triton_q32", "triton_q64"]
    assert [config.parameters() for config in configs] == [
        {"block_q": 32, "block_k": 32, "num_warps": 4, "num_stages": 1},
        {"block_q": 64, "block_k": 32, "num_warps": 4, "num_stages": 1},
    ]


def test_measurement_k_stage_pairs_are_not_confounded():
    from kernel_lab.attention_experiments import K_STAGE_PAIRS, get_attention_configs

    configs = {config.name: config.parameters() for config in get_attention_configs("k-stages")}
    assert len(configs) == 4
    assert {(config["block_k"], config["num_stages"]) for config in configs.values()} == {(32, 1), (64, 1), (32, 2), (64, 2)}
    assert all(config["block_q"] == 32 and config["num_warps"] == 4 for config in configs.values())
    for _, first, second, changed in K_STAGE_PAIRS:
        assert [key for key in configs[first] if configs[first][key] != configs[second][key]] == [changed]
    with pytest.raises(ValueError, match="Unknown fixed experiment"):
        get_attention_configs("automatic-search")


def test_measurement_fixed_configuration_closures(monkeypatch):
    import tools.attention_benchmark as benchmark
    from kernel_lab.attention_experiments import get_attention_configs

    monkeypatch.setattr(benchmark, "triton_attention", lambda q, k, v, **kwargs: kwargs)
    methods = benchmark.implementations("q", "k", "v", True, "k-stages")
    custom = [method for method in methods if method[0].startswith("triton_")]
    assert len(methods) == 8 and len(custom) == 4
    for method, config in zip(custom, get_attention_configs("k-stages"), strict=True):
        name, fn, required, _ = method
        assert name == config.name and required
        assert fn() == {"causal": True, **config.parameters()}


def test_measurement_experiments_save_to_distinct_files(tmp_path):
    from tools.attention_benchmark import save_report

    save_report({"configuration": {"experiment": "query"}, "cases": []}, tmp_path)
    baseline = (tmp_path / "attention_benchmark.json").read_bytes()
    save_report({"configuration": {"experiment": "k-stages"}, "cases": []}, tmp_path)
    assert (tmp_path / "attention_benchmark.json").read_bytes() == baseline
    for stem in ("attention_benchmark", "attention_k_stages_benchmark"):
        assert (tmp_path / f"{stem}.json").is_file()
        assert "num_stages" in (tmp_path / f"{stem}.csv").read_text(encoding="utf-8")


def test_measurement_k_stage_case_keeps_all_configurations():
    from types import SimpleNamespace
    from kernel_lab.attention_experiments import get_attention_configs
    from tools.attention_benchmark import build_case

    args = SimpleNamespace(experiment="k-stages", dtype="float16", rounds=1, samples=5, inner_repeats=2, warmup=1)
    with torch.inference_mode():
        case = build_case((1, 1, 17, 32), False, torch.float16, args, 0)
    assert case["required_methods_passed"]
    assert case["triton_baseline"] == "triton_q32_k32_s1"
    assert set(case["input_sha256"]) == {"q", "k", "v"}
    assert all(len(value) == 64 for value in case["input_sha256"].values())
    by_name = {row["name"]: row for row in case["implementations"]}
    for config in get_attention_configs("k-stages"):
        row = by_name[config.name]
        assert row["triton_configuration"] == config.parameters()
        assert row["status"] == "measured" and row["summary"]["sample_count"] == 5
        assert case["triton_baseline"] in row["relative_median_ratios"]


@pytest.mark.parametrize("operator", ["matmul", "attention"])
def test_measurement_legacy_ir_cli_in_isolated_output(tmp_path, monkeypatch, operator):
    """真实重跑旧 CLI，但将输出和出处副本隔离，不覆盖已有 IR 基线。"""
    import json
    from pathlib import Path
    import sys
    import tools.inspect_compilation as inspection

    original_root = Path(inspection.__file__).resolve().parents[1]
    for relative in (
        "kernel_lab/matmul.py", "kernel_lab/attention_triton.py", "kernel_lab/attention_reference.py",
        "kernel_lab/attention_experiments.py", "tools/inspect_compilation.py",
    ):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((original_root / relative).read_bytes())
    monkeypatch.setattr(inspection, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["inspect_compilation.py", "--operator", operator])
    inspection.main()
    folder = "ir" if operator == "matmul" else "attention_ir"
    report = json.loads((tmp_path / "results" / folder / "comparison.json").read_text(encoding="utf-8"))
    assert report["passed"] and len(report["cases"]) == 2
    if operator == "attention":
        assert report["shape_BHND"] == [1, 2, 257, 64]
        assert report["causal"] and report["dtype"] == "float16" and report["seed"] == 1235
        assert [case["name"] for case in report["cases"]] == ["triton_q32", "triton_q64"]


def test_repeat_run_plan_is_fixed_before_measurement():
    from tools.repeat_attention_benchmark import make_run_plan

    plan = make_run_plan(3)
    assert len(plan) == 6 and len({row["name"] for row in plan}) == 6
    for dtype in ("float16", "bfloat16"):
        rows = [row for row in plan if row["dtype"] == dtype]
        assert [row["repeat"] for row in rows] == [1, 2, 3]
        assert [row["order_seed"] for row in rows] == [4321, 14321, 24321]
        assert all(row["status"] == "pending" for row in rows)


@pytest.mark.parametrize("bad", [0, 1, 6, True, 2.0])
def test_repeat_rejects_invalid_process_counts(bad):
    from tools.repeat_attention_benchmark import make_run_plan

    with pytest.raises(ValueError, match="2..5"):
        make_run_plan(bad)


def test_repeat_statistics_count_processes_not_replay_samples():
    from tools.repeat_attention_benchmark import process_statistics

    assert process_statistics([4.0, 10.0, 9.0]) == {"n_processes": 3, "median": 9.0, "min": 4.0, "max": 10.0}
    assert process_statistics([]) == {"n_processes": 0, "median": None, "min": None, "max": None}


@pytest.mark.parametrize("bad", [[0.0], [float("nan")], [float("inf")]])
def test_repeat_rejects_invalid_process_values(bad):
    from tools.repeat_attention_benchmark import process_statistics

    with pytest.raises(ValueError, match="finite and positive"):
        process_statistics(bad)


def _repeat_synthetic_observations():
    """仅供统计单元测试的人工记录，不保存为 GPU 性能证据。"""
    rows = []
    for index, values in enumerate([(4.0, 2.0, 3.0), (10.0, 10.0, 11.0), (9.0, 3.0, 4.0)]):
        for name, value in zip(("triton_q32_k32_s1", "triton_q32_k64_s2", "sdpa_flash"), values, strict=True):
            rows.append({"run": f"fixture_{index}", "pid": 100 + index, "dtype": "float16", "shape_BHND": [1, 2, 1024, 64],
                         "causal": False, "implementation": name, "status": "measured", "error": "", "median_ms": value, "sample_count": 60})
    return rows


def test_repeat_ratios_are_paired_inside_each_process():
    from tools.repeat_attention_benchmark import summarize_observations

    summaries, ratios = summarize_observations(_repeat_synthetic_observations(), 3)
    assert len(summaries) == 3 and all(row["statistics_ms"]["n_processes"] == 3 for row in summaries)
    paired = next(row for row in ratios if row["comparison"] == "A_over_D")
    assert [row["value"] for row in paired["process_ratios"]] == [2.0, 1.0, 3.0]
    assert paired["statistics"]["median"] == 2.0  # 不是 9 / 3 = 3，也不是把 180 个样本当独立进程。


def test_repeat_unavailable_optional_backend_is_not_zero_or_dropped():
    from tools.repeat_attention_benchmark import summarize_observations

    rows = _repeat_synthetic_observations()
    failed = next(row for row in rows if row["run"] == "fixture_1" and row["implementation"] == "sdpa_flash")
    failed.update(status="capture_failed", error="test-only unsupported reason", median_ms=None, sample_count=0)
    summaries, ratios = summarize_observations(rows, 3)
    flash = next(row for row in summaries if row["implementation"] == "sdpa_flash")
    assert flash["expected_processes"] == 3 and flash["statistics_ms"]["n_processes"] == 2
    assert flash["unavailable"] == [{"run": "fixture_1", "status": "capture_failed", "error": "test-only unsupported reason"}]
    assert next(row for row in ratios if row["comparison"] == "Flash_over_D")["statistics"]["n_processes"] == 2
    for row in rows:
        if row["implementation"] == "sdpa_flash":
            row.update(status="capture_failed", error="test-only unsupported reason", median_ms=None, sample_count=0)
    _, ratios = summarize_observations(rows, 3)
    missing = next(row for row in ratios if row["comparison"] == "Flash_over_D")
    assert missing["statistics"] == {"n_processes": 0, "median": None, "min": None, "max": None}


def test_repeat_duplicate_process_observation_is_rejected():
    from tools.repeat_attention_benchmark import summarize_observations

    rows = _repeat_synthetic_observations()
    with pytest.raises(ValueError, match="duplicate process"):
        summarize_observations(rows + [rows[0]], 3)


def test_repeat_rejects_incorrect_child_pid():
    import os
    from tools.repeat_attention_benchmark import validate_report

    data = {"completed": True, "passed": True, "process": {"pid": 123, "parent_pid": os.getpid(), "run_id": "fixture"}}
    with pytest.raises(ValueError, match="PID mismatch"):
        validate_report(data, {}, 456, {})


def test_repeat_rejects_source_drift_before_accepting_measurements():
    import os
    from kernel_lab.attention_experiments import get_attention_configs
    from tools.repeat_attention_benchmark import SETTINGS, validate_report

    data = {"completed": True, "passed": True, "process": {"pid": 123, "parent_pid": os.getpid(), "run_id": "fixture"},
            "configuration": {**SETTINGS, "dtype": "float16", "order_seed": 4321},
            "triton_configurations": {config.name: config.parameters() for config in get_attention_configs("k-stages")},
            "source_sha256": {f"fixture_{i}.py": "0" * 64 for i in range(5)}}
    with pytest.raises(ValueError, match="source hashes"):
        validate_report(data, {"dtype": "float16", "order_seed": 4321}, 123, {})


@pytest.mark.parametrize("requested", [None, "results/isolated_run"])
def test_measurement_output_directory_stays_in_project(tmp_path, monkeypatch, requested):
    import tools.attention_benchmark as benchmark

    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    path = benchmark.resolve_output_directory(requested)
    assert path.is_relative_to(tmp_path / "results")
    if requested is None:
        assert path == tmp_path / "results"


@pytest.mark.parametrize("requested", ["../mypaper", "results/../escape"])
def test_measurement_output_directory_rejects_escape(tmp_path, monkeypatch, requested):
    import tools.attention_benchmark as benchmark

    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="inside the project results"):
        benchmark.resolve_output_directory(requested)


def test_measurement_output_directory_rejects_existing_file(tmp_path, monkeypatch):
    import tools.attention_benchmark as benchmark

    path = tmp_path / "results" / "not_a_directory"
    path.parent.mkdir()
    path.write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="not a directory"):
        benchmark.resolve_output_directory("results/not_a_directory")


@pytest.mark.parametrize("link_is_results", [False, True])
def test_measurement_output_directory_rejects_symlink_escape(tmp_path, monkeypatch, link_is_results):
    import tools.attention_benchmark as benchmark

    project, outside = tmp_path / "project", tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    if link_is_results:
        (project / "results").symlink_to(outside, target_is_directory=True)
        requested = None
    else:
        (project / "results").mkdir()
        (project / "results" / "escape").symlink_to(outside, target_is_directory=True)
        requested = "results/escape"
    monkeypatch.setattr(benchmark, "ROOT", project)
    with pytest.raises(ValueError, match="project"):
        benchmark.resolve_output_directory(requested)


def test_repeat_offline_audit_uses_process_statistics():
    from tools.verify_attention_repeats import check_process_statistics

    check_process_statistics({"n_processes": 3, "median": 2.0, "min": 1.0, "max": 3.0}, [2.0, 1.0, 3.0])
    check_process_statistics({"n_processes": 0, "median": None, "min": None, "max": None}, [])
    with pytest.raises(ValueError, match="process-level statistics"):
        check_process_statistics({"n_processes": 180, "median": 3.0, "min": 1.0, "max": 3.0}, [2.0, 1.0, 3.0])


def test_repeat_offline_audit_rejects_cohort_escape(tmp_path, monkeypatch):
    import tools.verify_attention_repeats as audit

    monkeypatch.setattr(audit, "ROOT", tmp_path / "project")
    with pytest.raises(ValueError, match="cohort must stay inside"):
        audit.verify(tmp_path / "outside")


def test_repeat_offline_audit_resolves_historical_source_without_rewrite(tmp_path, monkeypatch):
    import tools.verify_attention_repeats as audit

    current = tmp_path / "tools" / "attention_benchmark.py"
    archived = tmp_path / "results" / "source_snapshots" / "fixture" / "tools" / "attention_benchmark.py"
    for path in (current, archived):
        path.parent.mkdir(parents=True, exist_ok=True)
    current.write_text("new test-only source", encoding="utf-8")
    archived.write_text("recorded test-only source", encoding="utf-8")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    assert audit.resolve_source("tools/attention_benchmark.py", audit.sha(archived)) == "archived"
    assert current.read_text(encoding="utf-8") == "new test-only source"


def test_nsight_preflight_decodes_windows_and_linux_output():
    from tools.preflight_nsight_compute import decode_output

    text = "WSL version: 2.6.3.0; kernel version: 6.6.87.2; Windows build: 26200"
    assert decode_output(text.encode("utf-16-le")) == text
    assert decode_output("工具检查\n".encode("utf-8")) == "工具检查"
    assert decode_output(b"") == ""


def test_nsight_preflight_metric_parser_ignores_logs_and_other_kernels():
    import csv
    import io
    from tools.preflight_nsight_compute import counter_metric_values

    stream = io.StringIO()
    stream.write("==PROF== synthetic parser fixture, not GPU evidence\n")
    writer = csv.writer(stream)
    writer.writerow(["ID", "Kernel Name", "Metric Name", "Metric Value"])
    writer.writerow(["0", "other_kernel", "sm__cycles_elapsed.avg", "9999"])
    writer.writerow(["1", "_vector_add_kernel", "sm__cycles_elapsed.avg", "1,024"])
    writer.writerow(["1", "_vector_add_kernel", "dram__bytes_read.sum", "0"])
    writer.writerow(["1", "_vector_add_kernel", "irrelevant_metric", "777"])
    assert counter_metric_values(stream.getvalue()) == {"sm__cycles_elapsed.avg": 1024.0, "dram__bytes_read.sum": 0.0}


@pytest.mark.parametrize("returncode", [0, 1])
def test_nsight_preflight_permission_error_overrides_exit_code_and_values(returncode):
    from tools.preflight_nsight_compute import classify_counter_access

    values = {"sm__cycles_elapsed.avg": 1024.0, "dram__bytes_read.sum": 0.0}
    assert classify_counter_access(returncode, "==ERROR== ERR_NVGPUCTRPERM", values, True) == "denied_by_permission"


@pytest.mark.parametrize("returncode,values,exported,expected", [
    (0, {"sm__cycles_elapsed.avg": 1.0, "dram__bytes_read.sum": 0.0}, True, "available"),
    (0, {"sm__cycles_elapsed.avg": 1.0, "dram__bytes_read.sum": 0.0}, False, "not_verified_collection_failed"),
    (1, {"sm__cycles_elapsed.avg": 1.0, "dram__bytes_read.sum": 0.0}, True, "not_verified_collection_failed"),
    (0, {}, True, "not_verified_collection_failed"),
    (0, {"sm__cycles_elapsed.avg": 1.0}, True, "not_verified_collection_failed"),
    (0, {"sm__cycles_elapsed.avg": float("nan"), "dram__bytes_read.sum": 0.0}, True, "not_verified_collection_failed"),
    (0, {"sm__cycles_elapsed.avg": 1.0, "dram__bytes_read.sum": float("inf")}, True, "not_verified_collection_failed"),
])
def test_nsight_preflight_requires_actual_counter_evidence(returncode, values, exported, expected):
    from tools.preflight_nsight_compute import classify_counter_access

    assert classify_counter_access(returncode, "", values, exported) == expected


def test_nsight_preflight_installation_path_failure_is_not_counter_access():
    from tools.preflight_nsight_compute import classify_counter_access

    text = "==ERROR== The installation directory must not contain whitespace characters on this platform."
    assert classify_counter_access(1, text, {}, False) == "not_tested_installation_path_whitespace"


def test_nsight_preflight_unsupported_gpu_is_not_permission_denial():
    from tools.preflight_nsight_compute import classify_counter_access

    assert classify_counter_access(1, "Unsupported GPU", {}, False) == "unsupported_gpu"
