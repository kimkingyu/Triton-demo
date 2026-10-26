#!/usr/bin/env bash
set -euo pipefail

ROOT="$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")"
VENV="$ROOT/.venv-wsl"
PYTHON="$VENV/bin/python"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CONFIG_FILE=/dev/null
export PIP_TIMEOUT=90
export PIP_RETRIES=2
export TRITON_CACHE_DIR="$ROOT/.cache/triton"

if [[ "$(uname -s)" != Linux ]]; then
    printf '%s\n' 'Run this script inside Ubuntu WSL2, not Windows Python.' >&2
    exit 1
fi

mkdir -p "$ROOT/.bootstrap" "$PIP_CACHE_DIR" "$TRITON_CACHE_DIR" "$ROOT/results"
if [[ ! -x "$PYTHON" ]]; then
    python3 -m venv --without-pip "$VENV"
fi

if ! "$PYTHON" -m pip --version >/dev/null 2>&1; then
    python3 - "$ROOT/.bootstrap/get-pip.py" <<'PY'
import hashlib
import pathlib
import sys
import urllib.request

path = pathlib.Path(sys.argv[1])
data = urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=60).read()
path.write_bytes(data)
print("Downloaded official pip bootstrap; sha256:", hashlib.sha256(data).hexdigest())
PY
    "$PYTHON" "$ROOT/.bootstrap/get-pip.py" --index-url https://pypi.org/simple
fi

# Headers are extracted locally when Ubuntu's python3-dev is absent.
python3 "$ROOT/tools/install_python_headers.py"

# Let the official PyTorch CUDA wheel select its compatible Triton dependency.
"$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1'
"$PYTHON" -m pip install --index-url https://pypi.org/simple 'numpy>=2,<3' 'pytest>=8,<10'
"$PYTHON" -m pip check
"$PYTHON" -m pip freeze --all > "$ROOT/requirements.lock.txt"
printf '\nEnvironment installed at %s\n' "$VENV"
