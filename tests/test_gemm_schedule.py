"""Static preset rules, normalization and generated tiling contracts."""

import copy
import json
import math

import pytest

from tensor_compiler.contract import CompileError, stable_hash
from tensor_compiler.execution import validate_backend
from tensor_compiler.gemm_schedule import (
    GEMM_POLICY_VERSION, GEMM_PRESETS, gemm_unit_decision,
    normalize_gemm_options, plan_gemm_schedule, resolve_gemm_config,
)


def schedule_for(m=65, n=129, k=97):
    inputs = [{"id": name, "shape": shape, "strides": [shape[1], 1],
               "dtype": "float16", "device": "cuda:0", "requires_grad": False}
              for name, shape in (("a", [m, k]), ("b", [k, n]))]
    node = {"id": "product", "op": "matmul", "inputs": ["a", "b"],
            "shape": [m, n], "dtype": "float16", "attrs": {}}
    unit = {"id": "u0", "kind": "matmul", "nodes": ["product"],
            "inputs": ["a", "b"], "outputs": ["product"], "domain_shape": [m, n]}
    return {"schema_version": 1, "name": "static_gemm", "inputs": inputs, "nodes": [node],
            "outputs": ["product"], "output_kind": "tensor", "units": [unit]}


@pytest.mark.parametrize("target", ["triton", "tilelang"])
def test_default_cache_normalization(target):
    implicit = validate_backend(target)[1]
    explicit = validate_backend(target, {"gemm_config": "legacy", "num_stages": 2})[1]
    assert implicit == explicit == {"num_stages": 2}
    assert stable_hash(implicit) == stable_hash(explicit)
    hashes = {stable_hash(validate_backend(target, {"gemm_config": preset})[1])
              for preset in (*GEMM_PRESETS, "shape")}
    assert len(hashes) == 5


@pytest.mark.parametrize("bad", [True, False, None, 32, (64, 64, 32), [64, 64, 32], {}, "", "unknown", "WIDE"])
def test_bad_preset_rejected(bad):
    with pytest.raises(CompileError, match="gemm_config"):
        normalize_gemm_options({"gemm_config": bad})


@pytest.mark.parametrize("bad", [True, 0, 4, 2.0, "2", None])
def test_bad_stages_rejected(bad):
    with pytest.raises(CompileError, match="num_stages"):
        normalize_gemm_options({"num_stages": bad})


@pytest.mark.parametrize("bad", [True, [], (), [("gemm_config", "wide")], {"BM": 64}])
def test_arbitrary_options_rejected(bad):
    with pytest.raises(CompileError):
        normalize_gemm_options(bad)


@pytest.mark.parametrize("dims,effective", [
    ((63, 256, 256), "legacy"), ((64, 63, 256), "legacy"),
    ((64, 64, 31), "legacy"), ((64, 256, 257), "legacy"),
    ((64, 257, 256), "legacy"), ((64, 64, 32), "balanced"),
    ((64, 224, 256), "balanced"), ((64, 256, 224), "balanced"),
    ((64, 256, 256), "wide"), ((96, 1536, 768), "wide"),
    ((37, 193, 257), "legacy"), ((128, 512, 512), "wide"),
])
def test_shape_v1_boundaries(dims, effective):
    decision = resolve_gemm_config(*dims, {"gemm_config": "shape"})
    assert decision["effective_preset"] == effective
    assert tuple(decision[key] for key in ("BM", "BN", "BK")) == GEMM_PRESETS[effective]
    assert decision["requested_preset"] == "shape"
    assert decision["policy_version"] == GEMM_POLICY_VERSION == "shape-v1"
    assert decision["reason"].startswith("shape-v1:")


@pytest.mark.parametrize("dims", [(True, 32, 32), (0, 32, 32), (32, -1, 32), (32, 32, 1.0)])
def test_invalid_static_dimensions(dims):
    with pytest.raises(CompileError, match="positive integers"):
        resolve_gemm_config(*dims)


@pytest.mark.parametrize("preset", [*GEMM_PRESETS, "shape"])
@pytest.mark.parametrize("stages", [1, 2, 3])
def test_both_codegen_use_static_plan(preset, stages):
    from tensor_compiler.codegen import unit_source as triton_source
    from tensor_compiler.tilelang_codegen import unit_source as tilelang_source

    schedule = schedule_for()
    original = copy.deepcopy(schedule)
    unit = schedule["units"][0]
    options = {"gemm_config": preset, "num_stages": stages}
    decision = gemm_unit_decision(schedule, unit, options)
    bm, bn, bk = (decision[name] for name in ("BM", "BN", "BK"))
    plan = plan_gemm_schedule(schedule, options)
    assert json.loads(json.dumps(plan)) == {"policy_version": "shape-v1", "decisions": [decision]}
    for backend in (triton_source, tilelang_source):
        source, _, _, grid, launch = backend(schedule, unit, options=options)
        assert grid == (math.ceil(65 / bm), math.ceil(129 / bn))
        assert all(launch[key] == decision[key] for key in ("BM", "BN", "BK", "num_stages"))
        if backend is triton_source:
            assert "range(tl.cdiv(97, BK))" in source
            assert "tl.zeros((BM, BN), tl.float32)" in source
            assert launch["num_warps"] == 4
        else:
            assert f"T.alloc_shared(({bm}, {bk})" in source
            assert f"T.alloc_shared(({bk}, {bn})" in source
            assert f"T.alloc_fragment(({bm}, {bn})" in source
            assert f"T.Pipelined({math.ceil(97 / bk)}, num_stages={stages})" in source
            assert "disable_tma=True" in source
            assert launch["threads"] == 128
    assert schedule == original


def test_fusion_unit_identity_does_not_change_tile():
    schedule = schedule_for(64, 256, 256)
    decision = plan_gemm_schedule(schedule, {"gemm_config": "shape"})["decisions"][0]
    schedule["nodes"].append({"id": "relu", "op": "relu", "inputs": ["product"],
                              "shape": [64, 256], "dtype": "float16", "attrs": {}})
    unit = schedule["units"][0]
    unit.update(id="fused", nodes=["product", "relu"], outputs=["relu"])
    fused = gemm_unit_decision(schedule, unit, {"gemm_config": "shape"})
    assert {k: v for k, v in decision.items() if k != "unit_id"} == {
        k: v for k, v in fused.items() if k != "unit_id"}
