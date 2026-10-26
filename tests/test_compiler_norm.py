"""Schema 2、真实 FX overload 与独立 MLIR RMSNorm/SiLU 验证。"""

import copy
import operator
import subprocess

import pytest
import torch
import torch.nn.functional as F
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_compiler.contract import CompileError, UnsupportedGraphError, validate_graph, validate_schedule
from tensor_compiler.frontend import capture_graph
from tensor_compiler.interpreter import interpret_graph
from tensor_compiler.mlir import emit_mlir
from tensor_compiler.toolchain import ensure_tool, optimize_graph
from tensor_compiler.workloads import DUAL_WORKLOADS, WORKLOADS, benchmark_cases, ffn, rms_norm_workload, swiglu


DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def capture(fn, inputs):
    return capture_graph(fn, inputs, validate_cuda=False)


@pytest.mark.parametrize("fn", [
    lambda x, w: F.rms_norm(x, (17,), w, 1e-6),
    lambda x, w: F.rms_norm(input=x, normalized_shape=[17], weight=w, eps=1e-6),
    lambda x, w: torch.rms_norm(x, [17], w, eps=1e-6),
    lambda x, w: torch.ops.aten.rms_norm.default(x, [17], w, 1e-6),
    rms_norm_workload,
])
def test_norm_frontend_signatures(fn):
    inputs = (torch.randn(3, 17), torch.randn(17))
    graph = capture(fn, inputs)
    assert graph["schema_version"] == 2
    assert graph["nodes"] == [{"id": "v0", "op": "rms_norm", "inputs": ["arg0", "arg1"],
                                "shape": [3, 17], "dtype": "float32", "attrs": {"eps": 1e-6}}]
    torch.testing.assert_close(interpret_graph(graph, inputs), fn(*inputs), rtol=1e-6, atol=1e-6)
    text = emit_mlir(graph)
    assert '"tcg.rms_norm"' in text and "eps = " in text
    assert "tcg.schema_version = 2 : i64" in text


@pytest.mark.parametrize("fn", [F.silu, lambda x: F.silu(x, False), lambda x: F.silu(input=x, inplace=False),
                              lambda x: torch.ops.aten.silu.default(x)])
def test_silu_frontend_signatures(fn):
    x = torch.randn(3, 17)
    graph = capture(fn, (x,))
    assert graph["nodes"][0]["op"] == "silu"
    assert graph["nodes"][0]["attrs"] == {}
    torch.testing.assert_close(interpret_graph(graph, (x,)), fn(x), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", [7, 29])
def test_norm_oracle_casts_only_after_affine(dtype, seed):
    torch.manual_seed(seed)
    x, w = torch.randn(13, 257, dtype=dtype), torch.randn(257, dtype=dtype)
    graph = capture(rms_norm_workload, (x, w))
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized * w.float()).to(dtype)
    torch.testing.assert_close(interpret_graph(graph, (x, w)), expected, rtol=0, atol=0)
    torch.testing.assert_close(rms_norm_workload(x, w), expected, rtol=1e-6 if dtype == torch.float32 else 0, atol=1e-6 if dtype == torch.float32 else 0)
    if dtype != torch.float32:
        # This fails if the implementation silently reintroduces the old
        # low-precision cast before multiplying the explicit weight.
        assert torch.count_nonzero(expected != normalized.to(dtype) * w) > 0


@pytest.mark.parametrize("fn", [rms_norm_workload, swiglu])
def test_actual_make_fx_targets(fn):
    # CUDA make_fx exposes _fused_rms_norm; CPU make_fx intentionally expands
    # into unsupported pow/mean/rsqrt primitives rather than this GPU contract.
    inputs = (torch.randn(3, 17, device="cuda"), torch.randn(17, device="cuda")) if fn is rms_norm_workload else (torch.randn(3, 17), torch.randn(3, 17))
    gm = make_fx(fn)(*inputs)
    graph = capture(gm, inputs)
    assert [n["op"] for n in graph["nodes"]] == (["rms_norm"] if fn is rms_norm_workload else ["silu", "mul"])
    torch.testing.assert_close(interpret_graph(graph, inputs), fn(*inputs), rtol=1e-6, atol=1e-6)


def test_fused_norm_auxiliary_statistics_rejected():
    graph = Graph()
    x, w = graph.placeholder("x"), graph.placeholder("w")
    result = graph.call_function(torch.ops.aten._fused_rms_norm.default, (x, [17], w, 1e-6))
    aux = graph.call_function(operator.getitem, (result, 1))
    graph.output(aux)
    with pytest.raises(UnsupportedGraphError, match="auxiliary"):
        capture(GraphModule({}, graph), (torch.randn(3, 17), torch.randn(17)))


@pytest.mark.parametrize("eps", [None, 0, -1e-6, float("nan"), float("inf"), True])
def test_norm_frontend_rejects_bad_eps(eps):
    def fn(x, w):
        return F.rms_norm(x, [17], w, eps=eps)
    with pytest.raises(UnsupportedGraphError, match="eps"):
        capture(fn, (torch.randn(3, 17), torch.randn(17)))


@pytest.mark.parametrize("shape", [(16,), (1, 17), (3, 17)])
def test_norm_frontend_rejects_bad_weight(shape):
    with pytest.raises(UnsupportedGraphError, match="weight|normalized_shape"):
        capture(lambda x, w: F.rms_norm(x, [17], w, 1e-6), (torch.randn(3, 17), torch.randn(shape)))


@pytest.mark.parametrize("fn", [
    lambda x, w: F.rms_norm(x, [3, 17], w, 1e-6),
    lambda x, w: F.rms_norm(x, [16], w, 1e-6),
    lambda x, w: F.rms_norm(x, [17], None, 1e-6),
    lambda x, w: F.silu(x, inplace=True),
    lambda x, w: torch.ops.aten.silu_.default(x),
])
def test_norm_frontend_rejects_shape_weight_and_inplace(fn):
    with pytest.raises(UnsupportedGraphError):
        capture(fn, (torch.randn(3, 17), torch.randn(17)))


def test_norm_rejects_implicit_module_weight():
    module = torch.nn.RMSNorm(17, eps=1e-6).eval()
    with pytest.raises(UnsupportedGraphError, match="get_attr|call_module"):
        capture(module, (torch.randn(3, 17),))


def norm_graph():
    graph = capture(rms_norm_workload, (torch.randn(3, 17), torch.randn(17)))
    for spec in graph["inputs"]:
        spec["device"] = "cuda:0"
    return graph


@pytest.mark.parametrize("op", ["rms_norm", "silu"])
def test_schema1_forbids_new_ops(op):
    graph = norm_graph() if op == "rms_norm" else capture(F.silu, (torch.randn(3, 17),))
    graph["schema_version"] = 1
    with pytest.raises(CompileError, match="schema 1"):
        validate_graph(graph)


def test_schema1_old_graph_still_accepted():
    graph = capture(torch.relu, (torch.randn(3, 17),))
    graph["schema_version"] = 1
    validate_graph(graph)
    assert "tcg.schema_version = 1 : i64" in emit_mlir(graph)


@pytest.mark.parametrize("change", ["eps_missing", "eps_zero", "eps_nan", "eps_bool", "weight_rank", "weight_width", "shape", "arity", "extra_attr"])
def test_norm_contract_rejects_invalid_nodes(change):
    graph = norm_graph()
    node = graph["nodes"][0]
    if change == "eps_missing":
        node["attrs"] = {}
    elif change.startswith("eps_"):
        node["attrs"]["eps"] = {"eps_zero": 0, "eps_nan": float("nan"), "eps_bool": True}[change]
    elif change == "weight_rank":
        graph["inputs"][1].update(shape=[1, 17], strides=[17, 1])
    elif change == "weight_width":
        graph["inputs"][1]["shape"] = [16]
    elif change == "shape":
        node["shape"] = [3, 16]
    elif change == "arity":
        node["inputs"] = ["arg0"]
    else:
        node["attrs"]["axis"] = -1
    with pytest.raises(CompileError):
        validate_graph(graph)


@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_norm_mlir_roundtrip_standalone_unit(tmp_path, fusion, dtype):
    graph = norm_graph()
    for value in graph["inputs"] + graph["nodes"]:
        value["dtype"] = dtype
    schedule, _ = optimize_graph(graph, tmp_path, fusion=fusion)
    assert schedule["schema_version"] == 2
    assert schedule["nodes"] == graph["nodes"]
    assert schedule["units"] == [{"id": "u0", "kind": "rms_norm", "inputs": ["arg0", "arg1"],
                                   "outputs": ["v0"], "nodes": ["v0"], "domain_shape": [3, 17]}]
    validate_schedule(schedule)


@pytest.mark.parametrize("old,new", [
    ("eps = 9.99999999999999955e-07 : f64", "eps = 0.0 : f64"),
    ("eps = 9.99999999999999955e-07 : f64", "eps = -1.0 : f64"),
    ("eps = 9.99999999999999955e-07 : f64", "eps = 0x7FF0000000000000 : f64"),
    ("eps = 9.99999999999999955e-07 : f64", "eps = 0x7FF8000000000000 : f64"),
    ("eps = 9.99999999999999955e-07 : f64", "eps = 1.0e-6 : f32"),
    (", eps = 9.99999999999999955e-07 : f64", ""),
    ("tensor<17xf32>", "tensor<16xf32>"),
    ("tensor<17xf32>", "tensor<1x17xf32>"),
    ("tcg.schema_version = 2 : i64", "tcg.schema_version = 1 : i64"),
    ("tcg.schema_version = 2 : i64", "tcg.schema_version = 3 : i64"),
    ("tcg.schema_version = 2 : i64", "tcg.schema_version = 2 : i32"),
])
def test_norm_mlir_rejects_invalid_raw_input(tmp_path, old, new):
    text = emit_mlir(norm_graph())
    assert old in text
    source = tmp_path / "bad.mlir"
    source.write_text(text.replace(old, new), encoding="utf-8")
    result = subprocess.run([str(ensure_tool()), str(source), "--output", str(tmp_path / "out.mlir"),
                             "--json-output", str(tmp_path / "out.json"), "--dump-dir", str(tmp_path / "passes"),
                             "--fusion", "on"], capture_output=True, text=True, timeout=30)
    assert result.returncode == 1 and result.stderr


@pytest.mark.parametrize("fusion", [False, True])
def test_silu_mlir_pointwise_and_matmul_epilogue(tmp_path, fusion):
    def fn(x, w):
        return F.silu(x @ w) * 0.5
    graph = capture(fn, (torch.randn(3, 17, dtype=torch.float16), torch.randn(17, 31, dtype=torch.float16)))
    for spec in graph["inputs"]:
        spec["device"] = "cuda:0"
    schedule, _ = optimize_graph(graph, tmp_path, fusion=fusion)
    assert [n["op"] for n in schedule["nodes"] if n["op"] != "constant"] == ["matmul", "silu", "mul"]
    assert len(schedule["units"]) == (1 if fusion else 3)
    assert schedule["units"][0]["kind"] == "matmul"


def test_norm_schedule_rejects_row_fusion(tmp_path):
    schedule, _ = optimize_graph(norm_graph(), tmp_path, fusion=True)
    bad = copy.deepcopy(schedule)
    bad["units"][0]["kind"] = "row"
    with pytest.raises(CompileError, match="standalone"):
        validate_schedule(bad)
    bad = copy.deepcopy(schedule)
    bad["units"][0]["domain_shape"] = [3, 16]
    with pytest.raises(CompileError, match="domain"):
        validate_schedule(bad)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ffn_frontend_explicit_weights_and_per_node_oracle(dtype):
    torch.manual_seed(37)
    inputs = tuple(torch.randn(shape, dtype=dtype) * 0.1 for shape in [(3, 17), (17,), (17, 31), (17, 31), (31, 17)])
    graph = capture(ffn, inputs)
    assert [n["op"] for n in graph["nodes"]] == ["rms_norm", "matmul", "silu", "matmul", "mul", "matmul", "add"]
    torch.testing.assert_close(interpret_graph(graph, inputs), ffn(*inputs), rtol=0, atol=0)


def test_dual_workloads_preserve_original_matrix():
    assert set(WORKLOADS) == {"residual", "softmax", "matmul", "mlp"}
    assert len(benchmark_cases()) == 10
    assert DUAL_WORKLOADS == {"norm": rms_norm_workload, "swiglu": swiglu, "ffn": ffn}
