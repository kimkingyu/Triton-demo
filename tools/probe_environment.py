"""记录真实环境并执行 PyTorch + Triton GPU 冒烟测试。"""

import datetime as dt
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache" / "triton"))


def main() -> int:
    report = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "project_root": str(ROOT),
        "nsight_compute_available": shutil.which("ncu") is not None,
        "smoke_passed": False,
    }
    try:
        import torch
        import triton
        from kernel_lab import vector_add

        report["packages"] = {name: importlib.metadata.version(name) for name in ("torch", "triton", "numpy", "pytest")}
        report["torch_cuda_build"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if not report["cuda_available"]:
            raise RuntimeError("CUDA unavailable: CPU fallback is not an accepted environment check")
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": props.name,
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": props.total_memory,
            "multiprocessors": props.multi_processor_count,
            "torch_arch_list": torch.cuda.get_arch_list(),
        }
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        smi_result = subprocess.run(
            [smi, "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        report["nvidia_smi"] = {"returncode": smi_result.returncode, "stdout": smi_result.stdout.strip(), "stderr": smi_result.stderr.strip()}
        a = torch.arange(513, device="cuda", dtype=torch.float32)
        b = torch.ones_like(a)
        result = vector_add(a, b)
        torch.testing.assert_close(result, a + b, rtol=0, atol=0)
        matrix = torch.eye(16, device="cuda")
        torch.testing.assert_close(matrix @ matrix, matrix, rtol=0, atol=0)
        torch.cuda.synchronize()
        report["smoke_passed"] = True
        report["smoke_checks"] = ["PyTorch GPU matmul", "Triton vector_add with a masked tail"]
        report["triton_cache_dir"] = os.environ["TRITON_CACHE_DIR"]
        report["kernel_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "kernel_lab").glob("*.py"))}
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    destination = ROOT / "results" / "environment.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["smoke_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
