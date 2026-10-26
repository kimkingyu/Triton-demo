"""Schedule-driven TileLang correctness tests; absent dependencies are failures."""

import hashlib
from pathlib import Path

import pytest
import torch
import tilelang

from tensor_compiler.contract import CompileError, contiguous_strides
from tensor_compiler.tilelang_codegen import load_generated_unit, unit_source


def _input(name, shape, dtype="float32"):
    return {"id": name, "shape": shape, "strides": contiguous_strides(shape), "dtype": dtype,
            "device": "cuda:0", "requires_grad": False}


def _node(name, op, inputs, shape, dtype="float32", attrs=None):
    return {"id": name, "op": op, "inputs": inputs, "shape": shape, "dtype": dtype, "attrs": attrs or {}}


def _schedule(inputs, nodes, outputs, *, domain=None, kind="pointwise", version=1):
    unit = {"id": "u0", "kind": kind, "nodes": [node["id"] for node in nodes if node["op"] != "constant"],
            "inputs": [value["id"] for value in inputs], "outputs": outputs, "domain_shape": domain or nodes[-1]["shape"]}
    return {"schema_version": version, "name": "arbitrary_schedule_not_a_workload", "inputs": inputs, "nodes": nodes,
            "outputs": outputs, "output_kind": "tuple" if len(outputs) > 1 else "tensor", "units": [unit]}


def _run(schedule, arguments, directory, options=None):
    generated = load_generated_unit(schedule, schedule["units"][0], directory, options=options)
    values = {value["id"]: value for value in schedule["inputs"] + schedule["nodes"]}
    outputs = [torch.empty(values[name]["shape"], dtype=getattr(torch, values[name]["dtype"]), device="cuda")
               for name in generated.output_ids]
    generated.launch(arguments, outputs)
    torch.cuda.synchronize()
    assert generated.last_compiled is generated.kernel
    return generated, outputs


def test_dependency_contract():
    assert tilelang.__version__.split("+")[0] == "0.1.15"
    assert torch.cuda.is_available(), "TileLang tests require the selected CUDA environment"


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_broadcast_multioutput_dtype_boundaries(tmp_path, dtype):
    inputs = [_input("x", [3, 17], dtype), _input("bias", [17], dtype), _input("scale", [1], dtype)]
    nodes = [_node("bias_scaled", "mul", ["bias", "scale"], [17], dtype),
             _node("sum", "add", ["x", "bias_scaled"], [3, 17], dtype),
             _node("active", "relu", ["sum"], [3, 17], dtype)]
    schedule = _schedule(inputs, nodes, ["bias_scaled", "sum", "active"])
    x, bias, scale = [torch.randn(value["shape"], device="cuda", dtype=getattr(torch, dtype)) for value in inputs]
    _, outputs = _run(schedule, [x, bias, scale], tmp_path)
    expected_bias = bias * scale
    expected = x + expected_bias
    for actual, wanted in zip(outputs, [expected_bias, expected, expected.clamp_min(0)], strict=True):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_relu_nan_negative_zero(tmp_path, dtype):
    inputs = [_input("x", [7], dtype)]
    schedule = _schedule(inputs, [_node("active", "relu", ["x"], [7], dtype)], ["active"])
    x = torch.tensor([float("nan"), -0.0, 0.0, -1.0, 1.0, float("inf"), -float("inf")], device="cuda", dtype=getattr(torch, dtype))
    _, (actual,) = _run(schedule, [x], tmp_path)
    expected = x.clamp_min(0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[1:]), torch.signbit(expected[1:]))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(32, 32, 32), (35, 37, 33)])
def test_gemm_tail_epilogue_multioutput(tmp_path, dtype, shape):
    m, n, k = shape
    inputs = [_input("a", [m, k], dtype), _input("b", [k, n], dtype), _input("bias", [n], dtype)]
    nodes = [_node("product", "matmul", ["a", "b"], [m, n], dtype),
             _node("biased", "add", ["product", "bias"], [m, n], dtype),
             _node("active", "relu", ["biased"], [m, n], dtype)]
    schedule = _schedule(inputs, nodes, ["product", "biased", "active"], kind="matmul")
    arguments = [torch.randn(value["shape"], dtype=getattr(torch, dtype), device="cuda") for value in inputs]
    _, outputs = _run(schedule, arguments, tmp_path)
    product = (arguments[0].float() @ arguments[1].float()).to(getattr(torch, dtype))
    biased = product + arguments[2]
    for actual, wanted in zip(outputs, [product, biased, biased.clamp_min(0)], strict=True):
        torch.testing.assert_close(actual, wanted, rtol=2e-2, atol=2e-2)
    # Once GEMM's rounded value is materialized, fused add/relu must round identically.
    torch.testing.assert_close(outputs[1], outputs[0] + arguments[2], rtol=0, atol=0)
    torch.testing.assert_close(outputs[2], outputs[1].clamp_min(0), rtol=0, atol=0)


@pytest.mark.parametrize("stages", [1, 2, 3])
def test_real_artifacts_and_stage_cache(tmp_path, stages):
    inputs = [_input("a", [32, 32], "float16"), _input("b", [32, 32], "float16")]
    schedule = _schedule(inputs, [_node("product", "matmul", ["a", "b"], [32, 32], "float16")], ["product"], kind="matmul")
    arguments = [torch.randn(32, 32, dtype=torch.float16, device="cuda") for _ in inputs]
    generated, _ = _run(schedule, arguments, tmp_path / "generated", options={"num_stages": stages})
    report = generated.export_artifacts(tmp_path / "export")
    assert {"source", "tilelang_ir", "cuda"} <= report["files"].keys()
    for item in report["files"].values():
        content = Path(item["path"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == item["sha256"]
        assert len(content) == item["bytes"] > 0
    resources = report["resources"]
    assert resources["execution_backend"] == "tvm_ffi"
    assert "--fmad=false" in resources["compile_flags"]
    assert resources["tilelang_version"].split("+")[0] == "0.1.15"
    assert generated.launch_options["num_stages"] == stages
    assert generated.kernel is load_generated_unit(schedule, schedule["units"][0], tmp_path / "cached", options={"num_stages": stages}).kernel


def test_rank4_broadcast_and_narrow_output(tmp_path):
    inputs = [_input("x", [2, 3, 5, 7]), _input("bias", [3, 1, 7])]
    nodes = [_node("negative_bias", "neg", ["bias"], [3, 1, 7]),
             _node("sum", "add", ["x", "negative_bias"], [2, 3, 5, 7])]
    schedule = _schedule(inputs, nodes, ["negative_bias", "sum"])
    x, bias = [torch.randn(value["shape"], device="cuda") for value in inputs]
    _, outputs = _run(schedule, [x, bias], tmp_path)
    torch.testing.assert_close(outputs[0], -bias, rtol=0, atol=0)
    torch.testing.assert_close(outputs[1], x - bias, rtol=0, atol=0)


def test_noncanonical_and_row_rejected():
    inp = _input("x", [3, 17])
    inp["strides"] = [1, 3]
    schedule = _schedule([inp], [_node("active", "relu", ["x"], [3, 17])], ["active"])
    with pytest.raises(CompileError, match="canonical contiguous"):
        unit_source(schedule, schedule["units"][0])
    inp["strides"] = [17, 1]
    schedule = _schedule([inp], [_node("total", "sum", ["x"], [3, 1], attrs={"dim": -1, "keepdim": True})], ["total"], kind="row", domain=[3, 17])
    with pytest.raises(CompileError, match="generic row/reduction"):
        unit_source(schedule, schedule["units"][0])


@pytest.mark.parametrize("options", [{"num_stages": 0}, {"num_stages": 4}, {"num_stages": True}, {"BM": 64}, {"enable_fast_math": True}])
def test_uncontrolled_options_rejected(options):
    schedule = _schedule([_input("x", [7])], [_node("active", "relu", ["x"], [7])], ["active"])
    with pytest.raises(CompileError, match="num_stages"):
        unit_source(schedule, schedule["units"][0], options=options)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_silu_node(tmp_path, dtype):
    schedule = _schedule([_input("x", [3, 19], dtype)], [_node("activated", "silu", ["x"], [3, 19], dtype)], ["activated"], version=2)
    x = torch.randn(3, 19, device="cuda", dtype=getattr(torch, dtype))
    _, (actual,) = _run(schedule, [x], tmp_path)
    torch.testing.assert_close(actual, torch.nn.functional.silu(x), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_rms_norm_final_cast_only(tmp_path, dtype):
    inputs = [_input("x", [13, 257], dtype), _input("weight", [257], dtype)]
    schedule = _schedule(inputs, [_node("norm", "rms_norm", ["x", "weight"], [13, 257], dtype, {"eps": 1e-5})],
                         ["norm"], kind="rms_norm", version=2)
    x, weight = [torch.randn(value["shape"], device="cuda", dtype=getattr(torch, dtype)) for value in inputs]
    _, (actual,) = _run(schedule, [x, weight], tmp_path)
    expected = torch.nn.functional.rms_norm(x, (257,), weight=weight, eps=1e-5)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_fp32_unintended_fma_disabled(tmp_path):
    inputs = [_input("x", [257]), _input("y", [257]), _input("bias", [257])]
    nodes = [_node("product", "mul", ["x", "y"], [257]),
             _node("sum", "add", ["product", "bias"], [257])]
    schedule = _schedule(inputs, nodes, ["sum"])
    arguments = [torch.full((257,), value, device="cuda") for value in (1 + 2 ** -23, 1 - 2 ** -23, -1.0)]
    _, (actual,) = _run(schedule, arguments, tmp_path)
    torch.testing.assert_close(actual, arguments[0] * arguments[1] + arguments[2], rtol=0, atol=0)
    assert torch.count_nonzero(actual).item() == 0


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_additional_pointwise_ops_and_scalar(tmp_path, dtype):
    inputs = [_input("x", [3, 19], dtype), _input("y", [19], dtype)]
    nodes = [{"id": "two", "op": "constant", "inputs": [], "shape": [], "dtype": "float64", "scalar": True,
              "attrs": {"scalar_kind": "float", "value": 2.0}},
             _node("difference", "sub", ["x", "y"], [3, 19], dtype),
             _node("ratio", "div", ["difference", "two"], [3, 19], dtype),
             _node("negative", "neg", ["ratio"], [3, 19], dtype),
             _node("result", "exp", ["negative"], [3, 19], dtype)]
    schedule = _schedule(inputs, nodes, ["result"])
    x, y = [torch.randn(value["shape"], device="cuda", dtype=getattr(torch, dtype)) for value in inputs]
    _, (actual,) = _run(schedule, [x, y], tmp_path)
    expected = torch.exp(-((x - y) / 2.0))
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_generated_launch_nondefault_stream_graph(tmp_path):
    inputs = [_input("x", [257]), _input("y", [257])]
    schedule = _schedule(inputs, [_node("sum", "add", ["x", "y"], [257])], ["sum"])
    x, y = [torch.randn(257, device="cuda") for _ in inputs]
    generated, (output,) = _run(schedule, [x, y], tmp_path)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x.fill_(0.125)
        generated.launch([x, y], [output])
    stream.synchronize()
    torch.testing.assert_close(output, x + y, rtol=0, atol=0)
    with torch.cuda.stream(stream):
        for _ in range(3):
            generated.launch([x, y], [output])
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        generated.launch([x, y], [output])
    old = output.clone()
    x.fill_(0.75)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, x + y, rtol=0, atol=0)
    assert not torch.equal(old, output)
