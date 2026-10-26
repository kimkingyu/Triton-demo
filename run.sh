#!/usr/bin/env bash
set -euo pipefail

ROOT="$(realpath "$(dirname "${BASH_SOURCE[0]}")")"
PYTHON="${KERNEL_LAB_PYTHON:-$ROOT/.venv-wsl/bin/python}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/.cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$ROOT/.cache/cuda}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$ROOT/.cache/tilelang}"
export PYTHONUNBUFFERED=1
HEADERS="$ROOT/.bootstrap/python-headers/usr/include"
if [[ -f "$HEADERS/python3.12/Python.h" ]]; then
    export C_INCLUDE_PATH="$HEADERS/python3.12:$HEADERS${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
    export CPLUS_INCLUDE_PATH="$HEADERS/python3.12:$HEADERS${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi

if [[ ! -x "$PYTHON" ]]; then
    printf '%s\n' 'Environment not installed. Run: bash tools/setup_wsl.sh' >&2
    exit 1
fi
mkdir -p "$ROOT/results" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"

COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$COMMAND" in
    info)
        exec "$PYTHON" "$ROOT/tools/probe_environment.py" "$@"
        ;;
    python)
        exec "$PYTHON" "$@"
        ;;
    test)
        exec "$PYTHON" -m pytest "$ROOT/tests" --junitxml="${KERNEL_LAB_JUNIT_XML:-$ROOT/results/pytest.xml}" "$@"
        ;;
    test-tilelang)
        mkdir -p "$ROOT/results/tilelang_upgrade"
        REPORT="${KERNEL_LAB_JUNIT_XML:-$ROOT/results/tilelang_upgrade/pytest-tilelang-$(date -u +%Y%m%dT%H%M%S)-$$.xml}"
        exec "$PYTHON" -m pytest "$ROOT/tests_tilelang" --junitxml="$REPORT" "$@"
        ;;
    bench)
        exec "$PYTHON" "$ROOT/tools/benchmark.py" "$@"
        ;;
    attention)
        exec "$PYTHON" "$ROOT/tools/attention_demo.py" "$@"
        ;;
    attention-triton)
        exec "$PYTHON" "$ROOT/tools/attention_triton_demo.py" "$@"
        ;;
    attention-bench)
        exec "$PYTHON" "$ROOT/tools/attention_benchmark.py" "$@"
        ;;
    attention-repeat)
        exec "$PYTHON" "$ROOT/tools/repeat_attention_benchmark.py" "$@"
        ;;
    ir)
        exec "$PYTHON" "$ROOT/tools/inspect_compilation.py" "$@"
        ;;
    attention-ir)
        exec "$PYTHON" "$ROOT/tools/inspect_compilation.py" --operator attention "$@"
        ;;
    all)
        bash "$ROOT/run.sh" info
        bash "$ROOT/run.sh" test -q
        bash "$ROOT/run.sh" bench
        bash "$ROOT/run.sh" attention
        bash "$ROOT/run.sh" attention-triton
        ;;
    help|--help|-h)
        printf '%s\n' \
            'Run inside Ubuntu WSL2:' \
            '  bash run.sh info       # environment and real GPU smoke test' \
            '  bash run.sh test -q    # correctness and boundary tests' \
            '  bash run.sh bench      # initial CUDA-event timings' \
            '  bash run.sh attention  # PyTorch dense/online Attention correctness and block trace' \
            '  bash run.sh attention-triton # real Triton Attention forward vs three references' \
            '  bash run.sh attention-bench # explicit SDPA backends and CUDA Graph timings' \
            '  bash run.sh attention-bench --experiment k-stages # fixed K32/64 x stages1/2 comparison' \
            '  bash run.sh attention-repeat # serial fresh-process repeats, three per dtype' \
            '  bash run.sh ir         # inspect two Matmul configurations and export IR/PTX diffs' \
            '  bash run.sh attention-ir # inspect Attention BLOCK_Q=32/64 IR/PTX and resources' \
            '  bash run.sh attention-ir --experiment k-stages # matching N1024 noncausal IR/PTX comparison' \
            '  bash run.sh all        # environment, tests, basic timings, both Attention demos' \
            '  bash run.sh python ... # project Python with local headers/cache configured' \
            '  bash run.sh test-tilelang # required optional-backend suite, missing dependency fails' \
            '  KERNEL_LAB_PYTHON=/absolute/path/to/.venv-wsl-tilelang/bin/python selects the experiment environment' \
            'Artifacts: results/environment.json, pytest.xml, benchmark.json, benchmark.csv, attention_reference.json, attention_triton.json' \
            'Source: kernel_lab/vector_add.py -> softmax.py -> matmul.py -> attention_reference.py -> attention_triton.py'
        ;;
    *)
        printf 'Unknown command: %s\n' "$COMMAND" >&2
        exit 2
        ;;
esac
