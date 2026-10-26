"""Restricted FX capture, textual MLIR and independent oracle correctness."""

import math
import shutil
import subprocess

import pytest
import torch
import torch.nn.functional as functional
from torch.fx import Graph, GraphModule

from tensor_compiler.contract import GuardError, UnsupportedGraphError, validate_graph
from tensor_compiler.frontend import capture_graph
from tensor_compiler.interpreter import interpret_graph
from tensor_compiler.mlir import emit_mlir


def capture(fn, inputs):
    return capture_graph(fn, inputs, validate_cuda=False)


@pytest.mark.parametrize("fn,op", [
    (lambda a, b: a + b, "add"), (lambda a, b: torch.add(a, b), "add"),
    (lambda a, b: a.add(b), "add"), (lambda a, b: a - b, "sub"),
    (lambda a, b: torch.subtract(a, b), "sub"),
    (lambda a, b: a * b, "mul"), (lambda a, b: torch.multiply(a, b), "mul"),
    (lambda a, b: a / b, "div"), (lambda a, b: torch.true_divide(a, b), "div"),
    (lambda a, b: a.div(b), "div"),
])
def test_compiler_frontend_binary_mapping(fn, op):
    inputs = (torch.randn(3, 5), torch.rand(5) + 0.5)
    graph = capture(fn, inputs)
    assert graph["nodes"][-1]["op"] == op
    assert graph["nodes"][-1]["shape"] == [3, 5]
    torch.testing.assert_close(interpret_graph(graph, inputs), fn(*inputs))


@pytest.mark.parametrize("fn,op", [
    (lambda x: -x, "neg"), (torch.neg, "neg"), (lambda x: x.negative(), "neg"),
    (torch.relu, "relu"), (lambda x: x.relu(), "relu"),
    (functional.relu, "relu"), (lambda x: functional.relu(x, inplace=False), "relu"),
    (torch.exp, "exp"), (lambda x: x.exp(), "exp"),
])
def test_compiler_frontend_unary_mapping(fn, op):
    inputs = (torch.randn(2, 7),)
    graph = capture(fn, inputs)
    assert graph["nodes"][-1]["op"] == op
    torch.testing.assert_close(interpret_graph(graph, inputs), fn(*inputs))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fn", [
    lambda x: torch.sum(x, dim=-1, keepdim=True),
    lambda x: x.sum(1, True),
    lambda x: torch.amax(x, dim=(-1,), keepdim=True),
    lambda x: x.amax(dim=[1], keepdim=True),
])
def test_compiler_frontend_reduction_mapping(dtype, fn):
    inputs = (torch.randn(3, 7, dtype=dtype),)
    graph = capture(fn, inputs)
    assert graph["nodes"][-1]["attrs"] == {"axis": -1, "keepdim": True}
    assert graph["nodes"][-1]["shape"] == [3, 1]
    torch.testing.assert_close(interpret_graph(graph, inputs), fn(*inputs), rtol=0, atol=0)


@pytest.mark.parametrize("fn", [lambda a, b: a @ b, torch.matmul, lambda a, b: a.matmul(b)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compiler_frontend_matmul(fn, dtype):
    inputs = (torch.randn(3, 5, dtype=dtype), torch.randn(5, 7, dtype=dtype))
    graph = capture(fn, inputs)
    assert graph["nodes"][-1]["op"] == "matmul"
    assert graph["nodes"][-1]["shape"] == [3, 7]
    torch.testing.assert_close(interpret_graph(graph, inputs), fn(*inputs), rtol=0, atol=0)


def test_compiler_frontend_broadcast_strides_and_contiguous_results():
    inputs = (torch.randn(5, 8).t()[:, ::2], torch.randn(1).expand(3))
    graph = capture(lambda x, y: (x, x + y), inputs)
    assert graph["inputs"][0]["strides"] == list(inputs[0].stride())
    assert graph["inputs"][1]["strides"] == [0]
    direct, computed = interpret_graph(graph, inputs)
    assert direct is inputs[0]
    assert computed.is_contiguous()
    torch.testing.assert_close(computed, inputs[0] + inputs[1])


@pytest.mark.parametrize("shape", [(9,), (2, 3), (2, 1, 5), (1, 2, 3, 7)])
def test_compiler_frontend_rank_and_broadcast(shape):
    x, bias = torch.randn(shape), torch.randn(shape[-1])
    graph = capture(lambda a, b: a + b, (x, bias))
    assert graph["nodes"][-1]["shape"] == list(shape)
    torch.testing.assert_close(interpret_graph(graph, (x, bias)), x + bias)


@pytest.mark.parametrize("scalar", [-0.0, 0.5, 2, -3, 1e-20])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_compiler_frontend_weak_scalar(scalar, dtype):
    x = torch.randn(2, 7, dtype=dtype)
    # A default argument would become another FX placeholder; use a closure.
    def fn(value):
        return (scalar - value) / 2
    graph = capture(fn, (x,))
    assert graph["nodes"][0]["scalar"] is True
    assert graph["nodes"][0]["attrs"]["value"] == repr(scalar)
    assert graph["nodes"][1]["dtype"] == str(dtype).split(".")[-1]
    torch.testing.assert_close(interpret_graph(graph, (x,)), fn(x), rtol=0, atol=0)
    if type(scalar) is float and scalar == 0:
        assert math.copysign(1, float(graph["nodes"][0]["attrs"]["value"])) == -1


def test_compiler_frontend_output_identity_and_no_cse():
    def fn(x):
        first, second = x + 0, x + 0
        return x, first, first, second
    x = torch.randn(3, 7)
    graph = capture(fn, (x,))
    assert graph["outputs"][1] == graph["outputs"][2]
    assert graph["outputs"][1] != graph["outputs"][3]
    result = interpret_graph(graph, (x,))
    assert result[0] is x
    assert result[1] is result[2]
    assert result[1] is not result[3]
    assert result[1].data_ptr() != result[3].data_ptr()


def test_compiler_frontend_singleton_tuple_and_identity():
    x = torch.randn(3)
    single = capture(lambda x: (x,), (x,))
    assert single["output_kind"] == "tuple"
    assert interpret_graph(single, (x,)) == (x,)
    direct = capture(lambda x: x, (x,))
    assert direct["nodes"] == []
    assert interpret_graph(direct, (x,)) is x


def test_compiler_frontend_dynamo_graphmodule_tuple():
    x = torch.randn(3, 7)
    recorded = []
    # Test only Dynamo's capture boundary; this is explicitly not a GPU backend.
    def inspect_backend(gm, examples):
        recorded.append(capture(gm, examples))
        return lambda *args: interpret_graph(recorded[-1], args)
    fn = lambda x: torch.relu(x + 2)
    compiled = torch.compile(fn, backend=inspect_backend, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(x), fn(x))
    assert recorded[0]["output_kind"] == "tuple"


def test_compiler_frontend_aten_and_keyword_targets():
    graph = Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    add = graph.call_function(torch.ops.aten.add.Tensor, (x, y), {"alpha": 1})
    reduction = graph.call_function(torch.ops.aten.sum.dim_IntList, (add, [-1], True))
    graph.output((reduction, add))
    gm = GraphModule({}, graph)
    inputs = (torch.randn(3, 7), torch.randn(7))
    result = capture(gm, inputs)
    torch.testing.assert_close(interpret_graph(result, inputs), gm(*inputs))
    keyword = capture(lambda x, y: torch.add(input=x, other=y, alpha=1), inputs)
    assert keyword["nodes"][-1]["op"] == "add"


@pytest.mark.parametrize("fn", [
    lambda x: x.sin(), lambda x: x.view(-1), lambda x: x[0],
    lambda x: x.add_(1), lambda x: functional.relu(x, inplace=True),
    lambda x: torch.rand_like(x), lambda x: functional.dropout(x, training=True),
    lambda x: functional.dropout(x, training=False),
    lambda x: torch.sum(x, dim=0, keepdim=True),
    lambda x: torch.sum(x, dim=-1), lambda x: torch.sum(x),
    lambda x: torch.amax(x, dim=(0, 1), keepdim=True),
    lambda x: torch.sum(x, dim=-1, keepdim=True, dtype=torch.float64),
    lambda x: torch.add(x, x, alpha=2), lambda x: torch.div(x, 2, rounding_mode="floor"),
    lambda x: torch.add(x, x, out=x),
    lambda x: [x, x], lambda x: ((x,),), lambda x: (), lambda x: (x, 2),
    lambda x: x + True, lambda x: x + float("inf"), lambda x: x + float("nan"),
    lambda x: x + 2**70,
    lambda x: x if x.sum() > 0 else -x,
])
def test_compiler_frontend_reject_unsupported(fn):
    with pytest.raises(UnsupportedGraphError):
        capture(fn, (torch.randn(3, 7),))


@pytest.mark.parametrize("tensor", [
    torch.tensor(1.0), torch.empty(0, 3), torch.randn(1, 1, 1, 1, 1),
    torch.ones(3, dtype=torch.int32), torch.ones(3, dtype=torch.float64),
    torch.ones(3, dtype=torch.complex64), torch.randn(3, requires_grad=True),
    torch.randn(3, 3).to_sparse(),
])
def test_compiler_frontend_reject_input_shape_dtype_training(tensor):
    with pytest.raises(UnsupportedGraphError):
        capture(lambda x: x + 1, (tensor,))


@pytest.mark.parametrize("fn,inputs", [
    (lambda x, y: x + y, (torch.randn(3), torch.randn(3, dtype=torch.float16))),
    (lambda x, y: x + y, (torch.randn(3, 5), torch.randn(7))),
    (lambda x, y: x @ y, (torch.randn(3, 5), torch.randn(5, 7))),
    (lambda x, y: x @ y, (torch.randn(3, dtype=torch.float16), torch.randn(3, dtype=torch.float16))),
    (lambda x, y: x @ y, (torch.randn(3, 5, dtype=torch.float16), torch.randn(6, 7, dtype=torch.float16))),
    (lambda x: x, (torch.randn(3), torch.randn(3))),
    (lambda x, y: x + y, (torch.randn(3),)),
    (lambda x: x, (2,)), (lambda x: x, ()),
])
def test_compiler_frontend_reject_incompatible_graph(fn, inputs):
    with pytest.raises(UnsupportedGraphError):
        capture(fn, inputs)


def test_compiler_frontend_module_and_getattr_rejections():
    with pytest.raises(UnsupportedGraphError, match="training"):
        capture(torch.nn.ReLU(), (torch.randn(3),))
    class WithAttribute(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.ones(3))
        def forward(self, x):
            return x + self.bias
    with pytest.raises(UnsupportedGraphError, match="get_attr"):
        capture(WithAttribute().eval(), (torch.randn(3),))
    with pytest.raises(UnsupportedGraphError, match="call_module"):
        capture(torch.nn.Sequential(torch.nn.Sigmoid()).eval(), (torch.randn(3),))


def test_compiler_frontend_cuda_default_and_device_mismatch():
    with pytest.raises(UnsupportedGraphError, match="CUDA"):
        capture_graph(lambda x: x + 1, (torch.randn(3),))
    with pytest.raises(UnsupportedGraphError, match="devices"):
        capture(lambda x, y: x + y, (torch.randn(3), torch.randn(3, device="cuda")))


def test_compiler_frontend_oracle_guards():
    x = torch.randn(3, 7)
    graph = capture(lambda x: x + 1, (x,))
    for inputs in [(), (x.t(),), (x.double(),), (x.clone().requires_grad_(),), (3,)]:
        with pytest.raises(GuardError):
            interpret_graph(graph, inputs)


def test_compiler_frontend_mlir_syntax_and_identity():
    def fn(x):
        negative_zero = x * -0.0
        reduction = negative_zero.sum(-1, True)
        return reduction, reduction, x + 2
    graph = capture(fn, (torch.randn(3, 7),))
    validate_graph(graph)
    mlir = emit_mlir(graph)
    assert mlir.count("func.func @main") == 1
    assert 'tcg.output_kind = "tuple"' in mlir
    assert 'tcg.id = "arg0"' in mlir
    assert 'tcg.strides = array<i64: 7, 1>' in mlir
    assert 'tcg.device = "cpu"' in mlir
    assert 'value = -0.00000000000000000e+00 : f64' in mlir
    assert 'value = 2 : i64' in mlir
    assert 'axis = -1 : i64, keepdim = true' in mlir
    assert '"tcg.sum"' in mlir
    tool = shutil.which("mlir-opt-20")
    if tool:
        parsed = subprocess.run([tool, "--allow-unregistered-dialect"], input=mlir,
                                text=True, capture_output=True, check=False)
        assert parsed.returncode == 0, parsed.stderr


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_compiler_frontend_gpu_softmax_oracle(dtype):
    x = torch.randn(3, 37, device="cuda", dtype=dtype)
    def softmax(value):
        shifted = value - torch.amax(value, dim=-1, keepdim=True)
        exp = torch.exp(shifted)
        return exp / torch.sum(exp, dim=-1, keepdim=True)
    graph = capture_graph(softmax, (x,))
    assert graph["inputs"][0]["device"] == str(x.device)
    torch.testing.assert_close(interpret_graph(graph, (x,)), softmax(x), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compiler_frontend_gpu_tiny_mlp_oracle(dtype):
    inputs = (
        torch.randn(3, 5, device="cuda", dtype=dtype),
        torch.randn(5, 7, device="cuda", dtype=dtype),
        torch.randn(7, device="cuda", dtype=dtype),
        torch.randn(7, 2, device="cuda", dtype=dtype),
    )
    def mlp(x, first, bias, second):
        return torch.relu(x @ first + bias) @ second
    graph = capture_graph(mlp, inputs)
    torch.testing.assert_close(interpret_graph(graph, inputs), mlp(*inputs), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_compiler_frontend_gpu_strided_pointwise_alias(dtype):
    x = torch.randn(7, 10, device="cuda", dtype=dtype).t()[:, 1::2]
    bias = torch.randn(1, device="cuda", dtype=dtype).expand(3)
    def fn(x, bias):
        y = torch.relu(-(x - bias) * 0.5 + 2)
        return x, y, y, x + 2
    graph = capture_graph(fn, (x, bias))
    result = interpret_graph(graph, (x, bias))
    torch.testing.assert_close(result, fn(x, bias), rtol=0, atol=0)
    assert result[0] is x
    assert result[1] is result[2]
    assert result[1].is_contiguous()
    assert graph["inputs"][1]["strides"] == [0]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tuple_output", [False, True])
def test_compiler_frontend_mlir_tensor_types(dtype, tuple_output):
    def fn(x):
        return (x,) if tuple_output else x
    graph = capture(fn, (torch.randn(2, 3, dtype=dtype).t(),))
    mlir = emit_mlir(graph)
    element = {torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32"}[dtype]
    assert f"tensor<3x2x{element}>" in mlir
    assert "tcg.strides = array<i64: 1, 3>" in mlir
    kind = "tuple" if tuple_output else "tensor"
    assert f'tcg.output_kind = "{kind}"' in mlir
    tool = shutil.which("mlir-opt-20")
    if tool:
        parsed = subprocess.run([tool, "--allow-unregistered-dialect"], input=mlir,
                                text=True, capture_output=True, check=False)
        assert parsed.returncode == 0, parsed.stderr


@pytest.mark.parametrize("scalar", [-(2**63), 2**63 - 1, -1e-300, 1e300])
def test_compiler_frontend_mlir_extreme_scalar_literals(scalar):
    graph = capture(lambda x: x + scalar, (torch.randn(3),))
    mlir = emit_mlir(graph)
    assert graph["nodes"][0]["attrs"]["value"] == repr(scalar)
    tool = shutil.which("mlir-opt-20")
    if tool:
        parsed = subprocess.run([tool, "--allow-unregistered-dialect"], input=mlir,
                                text=True, capture_output=True, check=False)
        assert parsed.returncode == 0, parsed.stderr
