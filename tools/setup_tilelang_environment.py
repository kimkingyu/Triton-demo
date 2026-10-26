"""Create/reuse a project-local TileLang venv without changing the original venv.

Run with the original WSL interpreter via ``bash run.sh python ...``. The pip
CUDA CRT and NVVM pins are intentional: unbounded dependencies can otherwise
mix NVCC 13.0/PTXAS 9.0 with an NVVM that emits unsupported PTX 9.4.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import uuid


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked", action="store_true", help="install the already verified experiment lock")
    args = parser.parse_args(argv)
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        parser.error("use the configured Python 3.12 WSL environment, not Windows Python")
    base = ROOT / ".venv-wsl" / "bin" / "python"
    candidate = ROOT / ".venv-wsl-tilelang"
    if not base.is_file():
        parser.error("the original .venv-wsl must already exist")
    if candidate.is_symlink():
        parser.error("the candidate environment must not be a symlink to another environment")
    result_root = ROOT / "results" / "tilelang_upgrade"
    result_root.mkdir(parents=True, exist_ok=True)
    name = "setup_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
    log = result_root / (name + ".log")
    record = {"scope": "candidate venv only; original environment and system packages are not installed into",
              "candidate": str(candidate), "bootstrap_pip_python": str(base), "locked": args.locked}
    if not candidate.exists():
        subprocess.run(["/usr/bin/python3", "-m", "venv", "--without-pip", str(candidate)], check=True)
    if not (candidate / "pyvenv.cfg").is_file():
        parser.error("refusing to install into a directory that is not a virtual environment")
    lock = ROOT / "requirements.tilelang.lock.txt"
    command = [str(base), "-m", "pip", "--python", str(candidate / "bin" / "python"), "install",
               "--index-url", "https://pypi.org/simple", "--extra-index-url", "https://download.pytorch.org/whl/cu130",
               "-c", str(ROOT / "requirements.lock.txt")]
    if args.locked:
        if not lock.is_file():
            parser.error("the verified requirements.tilelang.lock.txt does not exist")
        command += ["-r", str(lock)]
    else:
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        extras = config["project"]["optional-dependencies"]
        command += ["-r", str(ROOT / "requirements.lock.txt"), *extras["tilelang-nvcc"], *extras["benchmark-reference"]]
    record["command"] = command
    record["original_lock_sha256"] = hashlib.sha256((ROOT / "requirements.lock.txt").read_bytes()).hexdigest()
    env = dict(os.environ, PIP_CONFIG_FILE="/dev/null", PIP_DISABLE_PIP_VERSION_CHECK="1",
               PIP_CACHE_DIR=str(ROOT / ".cache" / "pip"), PIP_TIMEOUT="90", PIP_RETRIES="2")
    with log.open("x", encoding="utf-8") as output:
        result = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=False)
        record["install_returncode"] = result.returncode
        if result.returncode == 0:
            checked = subprocess.run([str(candidate / "bin" / "python"), "-m", "pip", "check"],
                                     env=env, stdout=output, stderr=subprocess.STDOUT, check=False)
            record["pip_check_returncode"] = checked.returncode
    record["log"] = str(log)
    passed = record["install_returncode"] == 0 and record.get("pip_check_returncode") == 0
    if passed:
        freeze = subprocess.check_output([str(candidate / "bin" / "python"), "-m", "pip", "freeze", "--all"], text=True, env=env)
        if lock.is_file() and lock.read_text(encoding="utf-8") != freeze:
            record["freeze_error"] = "environment differs from verified lock; refusing to replace that lock"
            passed = False
        elif not lock.exists():
            lock.write_text(freeze, encoding="utf-8")
        record["freeze_sha256"] = hashlib.sha256(freeze.encode("utf-8")).hexdigest()
    record["passed"] = passed
    destination = result_root / (name + ".json")
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
