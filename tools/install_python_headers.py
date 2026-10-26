"""把与系统 Python 匹配的 Ubuntu 开发头文件解包到项目内，不执行 apt install。"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = ROOT / ".bootstrap"
HEADERS = BOOTSTRAP / "python-headers"


def command(args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=180, **kwargs)


def main():
    major_minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    if major_minor != "3.12":
        raise RuntimeError("This environment setup is pinned to Ubuntu Python 3.12")
    system_header = Path(sysconfig.get_path("include")) / "Python.h"
    if system_header.exists():
        print("System Python headers already available:", system_header)
        return
    target_header = HEADERS / "usr" / "include" / f"python{major_minor}" / "Python.h"
    if target_header.exists() and (HEADERS / "manifest.json").exists():
        print("Project-local Python headers already available:", target_header)
        return

    package = f"libpython{major_minor}-dev"
    installed_version = command(["dpkg-query", "-W", "-f=${Version}", f"libpython{major_minor}-stdlib"]).stdout.strip()
    metadata = command(["apt-cache", "show", f"{package}={installed_version}"]).stdout
    records = []
    for paragraph in metadata.split("\n\n"):
        record = {}
        for line in paragraph.splitlines():
            if line and not line[0].isspace() and ": " in line:
                key, value = line.split(": ", 1)
                record[key] = value
        if record.get("Version") == installed_version and record.get("Architecture") == "amd64":
            records.append(record)
    if not records or "SHA256" not in records[0] or "Filename" not in records[0]:
        raise RuntimeError(f"Matching Ubuntu package metadata unavailable for {package}={installed_version}")
    record = records[0]
    BOOTSTRAP.mkdir(exist_ok=True)
    deb = BOOTSTRAP / Path(record["Filename"]).name
    if not deb.exists():
        print("Downloading matching development headers:", package, installed_version, flush=True)
        command(["apt-get", "download", f"{package}={installed_version}"], cwd=BOOTSTRAP)
    digest = hashlib.sha256(deb.read_bytes()).hexdigest()
    if digest != record["SHA256"]:
        raise RuntimeError("Downloaded development package SHA256 does not match APT metadata")
    HEADERS.mkdir(exist_ok=True)
    command(["dpkg-deb", "--extract", str(deb), str(HEADERS)])
    if not target_header.exists():
        raise RuntimeError("Package extracted but Python.h was not found")
    manifest = {"package": package, "version": installed_version, "sha256": digest,
                "deb": str(deb), "header": str(target_header), "system_packages_modified": False}
    (HEADERS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
