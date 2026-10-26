"""在 WSL 内只读核对主机和既有 ncu，并有界测试真实计数器访问。

不安装工具、不修改系统 PATH/驱动/计数器权限/时钟设置。
项目记录写入唯一结果目录；工具自身的瞬时运行状态不等于持久系统配置变更。
"""

import argparse
import base64
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("sm__cycles_elapsed.avg", "dram__bytes_read.sum")
SOURCES = {
    "system_requirements": "https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html",
    "counter_permission": "https://developer.nvidia.com/ERR_NVGPUCTRPERM",
    "gpu_support": "https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/gpu-support.html",
}


def decode_output(raw):
    if not raw:
        return ""
    encoding = "utf-16-le" if raw[:200].count(b"\0") > 20 else "utf-8-sig"
    return raw.decode(encoding, errors="replace").strip("\ufeff\r\n")


def counter_metric_values(text):
    """ncu 输出可能夹杂进程日志，只接受实际 CSV 指标行。"""
    header, values = None, {}
    for row in csv.reader(io.StringIO(text)):
        if "Metric Name" in row and "Metric Value" in row and "Kernel Name" in row:
            header = row
        elif header is not None and len(row) == len(header):
            record = dict(zip(header, row, strict=True))
            if "_vector_add_kernel" not in record["Kernel Name"] or record["Metric Name"] not in METRICS:
                continue
            try:
                values[record["Metric Name"]] = float(record["Metric Value"].replace(",", ""))
            except ValueError:
                continue
    return values


def classify_counter_access(returncode, text, values, exported_report):
    lowered = text.lower()
    if "err_nvgpuctrperm" in lowered or "cuda_error_insufficient_privileges" in lowered:
        return "denied_by_permission"
    if "installation directory must not contain whitespace" in lowered:
        return "not_tested_installation_path_whitespace"
    if returncode == 0 and exported_report and set(values) == set(METRICS) and all(math.isfinite(value) for value in values.values()) and values[METRICS[0]] > 0 and values[METRICS[1]] >= 0:
        return "available"
    if "unsupported gpu" in lowered or "not supported on this gpu" in lowered:
        return "unsupported_gpu"
    return "not_verified_collection_failed"


def run_command(directory, name, command, timeout=45):
    record = {"command": [str(item) for item in command], "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "returncode": None}
    monotonic_start = time.perf_counter()
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        stdout, stderr = decode_output(result.stdout), decode_output(result.stderr)
        record["returncode"] = result.returncode
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = decode_output(exc.stdout or b""), decode_output(exc.stderr or b"")
        record["error"] = "bounded command timeout"
    except OSError as exc:
        stdout, stderr = "", f"{type(exc).__name__}: {exc}"
        record["error"] = stderr
    for suffix, text in (("stdout", stdout), ("stderr", stderr)):
        path = directory / f"{name}.{suffix}.log"
        path.write_text(text + "\n", encoding="utf-8")
        record[suffix + "_path"] = str(path.relative_to(ROOT))
    record["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    record["duration_monotonic_seconds"] = time.perf_counter() - monotonic_start
    return record, stdout, stderr


def windows_host_query():
    script = r'''
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = [Console]::OutputEncoding
$os = Get-CimInstance Win32_OperatingSystem
$computer = Get-CimInstance Win32_ComputerSystem
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
[pscustomobject]@{
  caption = $os.Caption
  version = $os.Version
  build_number = $os.BuildNumber
  architecture = $os.OSArchitecture
  total_physical_memory_bytes = [UInt64]$computer.TotalPhysicalMemory
  is_elevated = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
  video_controllers = @(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion)
} | ConvertTo-Json -Depth 4 -Compress
'''
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    executable = shutil.which("powershell.exe") or "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    return [executable, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncu", type=Path, required=True, help="existing Linux ncu executable; no installation is attempted")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Run with the project run.sh Python inside WSL")
    ncu = args.ncu.resolve()
    if not ncu.is_file() or not os.access(ncu, os.X_OK):
        parser.error("provided ncu is not an existing executable")
    with ncu.open("rb") as handle:
        if handle.read(4) != b"\x7fELF":
            parser.error("provided ncu is not a Linux ELF binary")
    label = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
    directory = (ROOT / "results" / "nsight_preflight" / label).resolve()
    if not directory.is_relative_to(ROOT.resolve()):
        parser.error("result directory resolves outside the project")
    directory.mkdir(parents=True, exist_ok=False)
    report = {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "scope": "Read-only toolchain/host inspection plus one bounded GPU counter smoke; not Attention bottleneck attribution",
              "ncu_path": str(ncu), "ncu_sha256": hashlib.sha256(ncu.read_bytes()).hexdigest(),
              "ncu_on_path": shutil.which("ncu"), "linux": {"platform": platform.platform(), "python": sys.version, "python_executable": sys.executable, "uid": os.getuid(), "dxg_exists": Path("/dev/dxg").exists()},
              "tools_on_path": {name: shutil.which(name) for name in ("ncu", "nsys", "nvcc", "nvdisasm", "cuobjdump", "nvidia-smi")},
              "official_sources": SOURCES, "commands": {}, "counter_access": "not_tested", "ready_for_attention_profiling": False,
              "clock_control": "none", "cache_control": "none", "persistent_configuration_changes": [], "dependencies_installed": False, "completed": False}
    target = directory / "preflight.json"

    def save():
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def execute(name, command, timeout=45):
        record, stdout, stderr = run_command(directory, name, command, timeout)
        report["commands"][name] = record
        save()
        return record, stdout, stderr

    save()
    host, stdout, _ = execute("windows_host", windows_host_query())
    if host["returncode"] == 0:
        try:
            report["windows_host"] = json.loads(stdout)
        except json.JSONDecodeError:
            report["windows_host_parse_error"] = "Host command did not return valid JSON; see raw logs"
    wsl = shutil.which("wsl.exe") or "/mnt/c/Windows/System32/wsl.exe"
    execute("wsl_version", [wsl, "--version"])
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    execute("gpu_driver", [smi, "--query-gpu=name,driver_version,compute_cap,memory.total", "--format=csv,noheader"])
    execute("installed_linux_packages", ["dpkg-query", "-W", "-f=${binary:Package} ${Version}\n", "nsight-compute*", "cuda-nsight-compute*"])
    plain, stdout, stderr = execute("plain_counter_smoke", [sys.executable, str(ROOT / "tools" / "nsight_counter_smoke.py")], timeout=90)
    report["plain_smoke_correctness_passed"] = plain["returncode"] == 0 and '"correctness_passed": true' in stdout
    version, stdout, _ = execute("ncu_version", [str(ncu), "--version"])
    report["ncu_version_output"] = stdout
    if version["returncode"] == 0:
        execute("ncu_supported_chips", [str(ncu), "--list-chips"])
        execute("ncu_help", [str(ncu), "--help"])
        query, query_text, query_error = execute("ncu_metric_query", [str(ncu), "--query-metrics", "--query-metrics-mode", "suffix", "--metrics", "sm__cycles_elapsed,dram__bytes_read"], timeout=90)
        report["requested_counter_names_found_in_query"] = {name: name in query_text for name in METRICS}
        report["metric_query_permission_denied"] = classify_counter_access(query["returncode"], query_text + "\n" + query_error, {}, False) == "denied_by_permission"
        report["metric_query_error_in_output"] = "==ERROR==" in query_text + query_error
        prefix = directory / "counter_smoke"
        command = [str(ncu), "--clock-control", "none", "--cache-control", "none", "--replay-mode", "kernel",
                   "--kernel-name-base", "function", "--kernel-name", "regex:.*_vector_add_kernel.*", "--launch-count", "1",
                   "--metrics", ",".join(METRICS), "--page", "raw", "--csv", "--export", str(prefix),
                   sys.executable, str(ROOT / "tools" / "nsight_counter_smoke.py")]
        smoke, stdout, stderr = execute("ncu_counter_smoke", command, timeout=180)
        values = counter_metric_values(stdout + "\n" + stderr)
        exported = prefix.with_suffix(".ncu-rep")
        report["collected_metric_values"] = values
        report["ncu_report"] = str(exported.relative_to(ROOT)) if exported.is_file() else None
        report["ncu_report_bytes"] = exported.stat().st_size if exported.is_file() else 0
        profile_status = classify_counter_access(smoke["returncode"], stdout + "\n" + stderr, values, report["ncu_report_bytes"] > 0)
        report["counter_smoke_status"] = profile_status
        report["counter_access"] = "denied_by_permission" if profile_status not in ("available", "denied_by_permission") and report["metric_query_permission_denied"] else profile_status
        report["ready_for_attention_profiling"] = profile_status == "available" and report["plain_smoke_correctness_passed"]
    else:
        report["counter_access"] = "not_tested_ncu_cannot_start"
    report["source_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ("tools/preflight_nsight_compute.py", "tools/nsight_counter_smoke.py", "kernel_lab/vector_add.py")}
    report["completed"] = True
    save()
    print(json.dumps({key: report[key] for key in ("ncu_path", "ncu_on_path", "ncu_version_output", "windows_host", "counter_access", "ready_for_attention_profiling", "collected_metric_values", "ncu_report_bytes", "persistent_configuration_changes") if key in report}, ensure_ascii=False, indent=2), flush=True)
    print("Saved:", target, flush=True)
    return 0  # 完成诊断不等于计数器可用；以 counter_access/ready 字段为准。


if __name__ == "__main__":
    raise SystemExit(main())
