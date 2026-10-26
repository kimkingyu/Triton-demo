"""Deterministic static GEMM presets; no device queries or performance sampling."""

from types import MappingProxyType

from .contract import CompileError, require

GEMM_POLICY_VERSION = "shape-v1"
GEMM_PRESETS = MappingProxyType({
    "legacy": (32, 32, 32),
    "balanced": (64, 64, 32),
    "wide": (64, 128, 32),
    "deep": (64, 64, 64),
})


def normalize_gemm_options(options=None):
    """Preserve the historical default identity, including explicit legacy."""
    options = {} if options is None else options
    if type(options) is not dict or set(options) - {"num_stages", "gemm_config"}:
        raise CompileError("backend_options supports only num_stages and gemm_config")
    stages = options.get("num_stages", 2)
    if type(stages) is not int or not 1 <= stages <= 3:
        raise CompileError("num_stages must be an integer in 1..3")
    preset = options.get("gemm_config", "legacy")
    if type(preset) is not str or preset not in (*GEMM_PRESETS, "shape"):
        raise CompileError("gemm_config must be legacy, balanced, wide, deep or shape")
    normalized = {"num_stages": stages}
    if preset != "legacy":
        normalized["gemm_config"] = preset
    return normalized


def resolve_gemm_config(M, N, K, options=None):
    """Resolve one GEMM using only its static dimensions and explicit options."""
    require(all(type(value) is int and value > 0 for value in (M, N, K)),
            "GEMM M/N/K must be positive integers")
    options = normalize_gemm_options(options)
    requested = options.get("gemm_config", "legacy")
    effective = requested
    reason = "explicit fixed preset" if requested != "legacy" else "legacy default or explicit legacy"
    if requested == "shape":
        if M < 64 or N < 64 or K < 32 or K % 32 != 0 or N % 32 != 0:
            effective = "legacy"
            reason = "shape-v1: M<64 or N<64 or K<32 or K%32!=0 or N%32!=0"
        elif N >= 256 and K >= 256:
            effective = "wide"
            reason = "shape-v1: aligned dimensions with N>=256 and K>=256"
        else:
            effective = "balanced"
            reason = "shape-v1: aligned dimensions below wide threshold"
    bm, bn, bk = GEMM_PRESETS[effective]
    return {"M": M, "N": N, "K": K, "requested_preset": requested,
            "effective_preset": effective, "BM": bm, "BN": bn, "BK": bk,
            "num_warps": 4, "threads": 128, "num_stages": options["num_stages"],
            "policy_version": GEMM_POLICY_VERSION, "reason": reason}


def gemm_unit_decision(schedule, unit, options=None):
    """Return a JSON-compatible decision for a validated leading GEMM unit."""
    options = normalize_gemm_options(options)
    if unit["kind"] != "matmul":
        return None
    nodes = {node["id"]: node for node in schedule["nodes"]}
    values = {value["id"]: value for value in schedule["inputs"] + schedule["nodes"]}
    matmuls = [nodes[name] for name in unit["nodes"] if nodes[name]["op"] == "matmul"]
    require(len(matmuls) == 1 and unit["nodes"][0] == matmuls[0]["id"],
            "GEMM plan requires one leading matmul per unit")
    node = matmuls[0]
    a, b = (values[name] for name in node["inputs"])
    require(len(a["shape"]) == len(b["shape"]) == 2, "GEMM plan requires 2D inputs")
    m, k = a["shape"]
    kb, n = b["shape"]
    require(k == kb and unit["domain_shape"] == [m, n], "GEMM plan dimensions mismatch")
    return {"node_id": node["id"], "unit_id": unit["id"],
            **resolve_gemm_config(m, n, k, options)}


def plan_gemm_schedule(schedule, options=None):
    """Build a static plan; fusion does not enter per-node selection."""
    options = normalize_gemm_options(options)
    return {"policy_version": GEMM_POLICY_VERSION,
            "decisions": [gemm_unit_decision(schedule, unit, options)
                          for unit in schedule["units"] if unit["kind"] == "matmul"]}
