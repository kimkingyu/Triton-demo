#!/usr/bin/env bash
# Run only in Linux / WSL2. Does not install or modify an existing environment.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
if [[ -z "${KERNEL_LAB_PYTHON:-}" ]]; then
    for candidate in \
        "$root/.venv-wsl-tilelang/bin/python" \
        "$root/.venv-wsl/bin/python" \
        "$root/../triton/.venv-wsl-tilelang/bin/python" \
        "$root/../triton/.venv-wsl/bin/python"; do
        if [[ -x "$candidate" ]]; then
            export KERNEL_LAB_PYTHON="$candidate"
            break
        fi
    done
fi
if [[ ! -x "${KERNEL_LAB_PYTHON:-}" ]]; then
    echo "Set KERNEL_LAB_PYTHON to the existing Linux/WSL compiler environment's Python." >&2
    exit 1
fi
if [[ -z "${CUDA_HOME:-}" ]]; then
    pip_cuda="$("$KERNEL_LAB_PYTHON" -c 'from pathlib import Path; import sysconfig; print(Path(sysconfig.get_path("purelib")) / "nvidia/cu13")')"
    if [[ -x "$pip_cuda/bin/nvcc" ]]; then export CUDA_HOME="$pip_cuda"; fi
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    # CUDA pip wheels may ship the SONAME file but not the linker-name symlink.
    for libdir in "$CUDA_HOME/lib" "$CUDA_HOME/lib64"; do
        if [[ -e "$libdir/libcudart.so" ]]; then break; fi
        for runtime in "$libdir"/libcudart.so.[0-9]*; do
            [[ -f "$runtime" ]] || continue
            key="$(printf '%s' "$runtime" | sha256sum | cut -c1-16)"
            linkdir="$root/.cache/cuda-link/$key"
            mkdir -p "$linkdir"
            [[ -L "$linkdir/libcudart.so" ]] || ln -s "$runtime" "$linkdir/libcudart.so"
            export LIBRARY_PATH="$linkdir${LIBRARY_PATH:+:$LIBRARY_PATH}"
            export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            break 2
        done
    done
fi
headers="$root/../triton/.bootstrap/python-headers/usr/include"
if [[ -f "$headers/python3.12/Python.h" ]]; then
    export C_INCLUDE_PATH="$headers/python3.12:$headers${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
    export CPLUS_INCLUDE_PATH="$headers/python3.12:$headers${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
export MAX_JOBS="${MAX_JOBS:-2}"
case "${1:-test}" in
  test)
    exec bash run.sh python -m pytest -q tests/test_cuda_rmsnorm_integration.py \
        --junitxml=results/cuda_rmsnorm/integration.xml ;;
  bench)
    target="${2:-triton}"
    case "$target" in triton|tilelang) ;; *) exit 2 ;; esac
    exec bash run.sh python -m tools.bench_cuda_rmsnorm --target "$target" \
        --output "results/cuda_rmsnorm/$target.json" ;;
  *) echo "Usage: bash tools/verify_cuda_rmsnorm.sh [test | bench [triton|tilelang]]" >&2; exit 2 ;;
esac
