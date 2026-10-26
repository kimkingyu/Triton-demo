"""真实独立 MLIR20 CLI 测试；不执行 GPU kernel，也不加载 MLIR 到 Python。"""
import json
import math
import os
from pathlib import Path
import subprocess

import pytest

from tensor_compiler.contract import validate_schedule

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def require_gpu():
    """覆盖旧 conftest 的 GPU fixture：本模块是独立 CPU 编译器测试。"""
    yield


@pytest.fixture(scope="session")
def tcg_opt():
    executable = Path(os.environ.get("TCG_OPT", ROOT / ".build/tensor_compiler/tcg-opt"))
    if not executable.is_file():
        pytest.skip("先用 compiler/CMakeLists.txt 构建独立 tcg-opt")
    return executable


def invoke(tcg_opt, tmp_path, text, fusion="on", ok=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "input.mlir"
    source.write_text(text, encoding="utf-8")
    output = tmp_path / "output.mlir"
    schedule = tmp_path / "output.json"
    result = subprocess.run(
        [str(tcg_opt), str(source), "--output", str(output), "--json-output", str(schedule),
         "--dump-dir", str(tmp_path / "dumps"), "--fusion", fusion],
        text=True, capture_output=True, timeout=30,
    )
    if not ok:
        assert result.returncode != 0, result.stdout
        assert result.stderr
        return result
    assert result.returncode == 0, result.stderr
    graph = validate_schedule(json.loads(schedule.read_text(encoding="utf-8")))
    return graph, output.read_text(encoding="utf-8"), tmp_path / "dumps"


def example(name):
    return (ROOT / "compiler" / f"{name}.mlir").read_text(encoding="utf-8")


def simple(body, outputs="%v0", result="tensor<7x33xf32>", kind="tensor"):
    return f'''module {{
      func.func @main(%a: tensor<7x33xf32> {{tcg.id = "arg0", tcg.strides = array<i64: 33, 1>, tcg.device = "cuda:0"}}) -> {result} attributes {{tcg.output_kind = "{kind}"}} {{
        {body}
        return {outputs} : {result.strip('()')}
      }}
    }}'''


@pytest.mark.parametrize("name,count,kind", [("residual", 3, "pointwise"), ("softmax", 5, "row"), ("matmul", 3, "matmul")])
@pytest.mark.parametrize("dtype", ["f16", "bf16", "f32"])
def test_real_fusion_units_and_pass_dumps(tcg_opt, tmp_path, name, count, kind, dtype):
    text = example(name).replace("f16" if name == "matmul" else "f32", dtype)
    if name == "matmul" and dtype == "f32":
        invoke(tcg_opt, tmp_path, text, ok=False)
        return
    off, off_ir, off_dumps = invoke(tcg_opt, tmp_path / "off", text, "off")
    on, on_ir, on_dumps = invoke(tcg_opt, tmp_path / "on", text)
    assert len(off["units"]) == count
    assert len(on["units"]) == 1
    assert on["units"][0]["kind"] == kind
    assert on["units"][0]["nodes"] == [f"v{i}" for i in range(count)]
    assert on["nodes"] == off["nodes"]
    assert '"tcg.fusion"' in on_ir and '"tcg.yield"' in on_ir
    assert '"tcg.fusion"' not in off_ir
    assert sorted(p.name for p in off_dumps.glob("*.mlir")) == ["00-input.mlir", "01-dce.mlir"]
    assert len(list(on_dumps.glob("*.mlir"))) == 6
    assert (on_dumps / "00-input.mlir").read_text() != (on_dumps / "05-dce.mlir").read_text()
    reloaded, _, _ = invoke(tcg_opt, tmp_path / "reparse", on_ir)
    assert reloaded == on


def test_dce_removes_whole_dead_chain_and_constant(tcg_opt, tmp_path):
    body = '''%s = "tcg.constant"() {id = "unused_scalar", value = 2 : i64} : () -> i64
      %d0 = "tcg.neg"(%a) {id = "dead0"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
      %d1 = "tcg.exp"(%d0) {id = "dead1"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
      %v0 = "tcg.relu"(%a) {id = "v0"} : (tensor<7x33xf32>) -> tensor<7x33xf32>'''
    graph, ir, dumps = invoke(tcg_opt, tmp_path, simple(body))
    assert [n["id"] for n in graph["nodes"]] == ["v0"]
    assert "dead0" not in ir and "unused_scalar" not in ir
    assert "dead0" in (dumps / "00-input.mlir").read_text()
    assert "dead0" not in (dumps / "01-dce.mlir").read_text()


@pytest.mark.parametrize("scalar,ty,kind,value", [("-0.000000e+00", "f64", "float", "-0.0"), ("2.5", "f64", "float", None), ("-3", "i64", "int", "-3")])
@pytest.mark.parametrize("reverse", [False, True])
def test_weak_scalar_preserves_kind_sign_and_operand_order(tcg_opt, tmp_path, scalar, ty, kind, value, reverse):
    operands = "%s, %a" if reverse else "%a, %s"
    types = f"{ty}, tensor<7x33xf32>" if reverse else f"tensor<7x33xf32>, {ty}"
    body = f'''%s = "tcg.constant"() {{id = "s", value = {scalar} : {ty}}} : () -> {ty}
      %v0 = "tcg.sub"({operands}) {{id = "v0"}} : ({types}) -> tensor<7x33xf32>
      %v1 = "tcg.neg"(%v0) {{id = "v1"}} : (tensor<7x33xf32>) -> tensor<7x33xf32>'''
    graph, _, _ = invoke(tcg_opt, tmp_path, simple(body, "%v1"))
    constant = graph["nodes"][0]
    assert constant["scalar"] and constant["shape"] == []
    assert constant["attrs"]["scalar_kind"] == kind
    if value is not None:
        assert constant["attrs"]["value"] == value
    if value == "-0.0":
        assert math.copysign(1.0, float(constant["attrs"]["value"])) < 0
    assert graph["nodes"][1]["inputs"] == (["s", "arg0"] if reverse else ["arg0", "s"])
    assert graph["units"][0]["inputs"] == (["s", "arg0"] if reverse else ["arg0", "s"])


def test_distinct_tuple_values_and_duplicate_alias_survive(tcg_opt, tmp_path):
    text = example("residual")
    text = text.replace('-> tensor<7x33xf32> attributes', '-> (tensor<7x33xf32>, tensor<7x33xf32>, tensor<7x33xf32>, tensor<7x33xf32>) attributes')
    text = text.replace('tcg.output_kind = "tensor"', 'tcg.output_kind = "tuple"')
    text = text.replace('return %v2 : tensor<7x33xf32>', 'return %v0, %v1, %v2, %v0 : tensor<7x33xf32>, tensor<7x33xf32>, tensor<7x33xf32>, tensor<7x33xf32>')
    graph, ir, _ = invoke(tcg_opt, tmp_path, text)
    assert graph["outputs"] == ["v0", "v1", "v2", "v0"]
    assert graph["units"][0]["outputs"] == ["v0", "v1", "v2"]
    assert len(graph["units"][0]["outputs"]) == 3
    assert '"tcg.yield"' in ir


def test_input_passthrough_has_no_fake_unit(tcg_opt, tmp_path):
    graph, _, _ = invoke(tcg_opt, tmp_path, simple("", "%a"))
    assert graph["outputs"] == ["arg0"]
    assert graph["nodes"] == graph["units"] == []


@pytest.mark.parametrize("old,new", [
    ('id = "v1"', 'id = "v0"'),
    ('tcg.id = "arg1"', 'tcg.id = "arg0"'),
    ('id = "v0"', 'id = "arg0"'),
    ('id = "v0"', 'id = "bad-id"'),
    ('tcg.device = "cuda:0"', 'tcg.device = "cpu"'),
    ('tcg.strides = array<i64: 33, 1>', 'tcg.strides = array<i64: -1, 1>'),
    ('tcg.strides = array<i64: 33, 1>', 'tcg.strides = array<i64: 1>'),
    ('tensor<33xf32>', 'tensor<32xf32>'),
    ('"tcg.relu"', '"tcg.unknown"'),
    ('tcg.output_kind = "tensor"', 'tcg.output_kind = "list"'),
    ('tensor<7x33xf32>', 'tensor<?x33xf32>'),
    ('tensor<7x33xf32>', 'tensor<0x33xf32>'),
    ('tensor<7x33xf32>', 'tensor<1x1x1x7x33xf32>'),
    ('tensor<7x33xf32>', 'tensor<f32>'),
    ('tcg.id = "arg0", ', ''),
    ('tcg.id = "arg0", ', 'tcg.requires_grad = true, tcg.id = "arg0", '),
    ('id = "v0"', 'id = "v0", ignored_semantics = true'),
])
def test_reject_bad_graphs(tcg_opt, tmp_path, old, new):
    invoke(tcg_opt, tmp_path, example("residual").replace(old, new), ok=False)


@pytest.mark.parametrize("old,new", [
    ('axis = -1 : i64', 'axis = 0 : i64'),
    ('axis = -1 : i64', 'axis = -1 : i32'),
    ('keepdim = true', 'keepdim = false'),
    ('tensor<7x1xf32>', 'tensor<7x2xf32>'),
])
def test_reject_invalid_reduction(tcg_opt, tmp_path, old, new):
    invoke(tcg_opt, tmp_path, example("softmax").replace(old, new), ok=False)


@pytest.mark.parametrize("literal,ty", [("0x7FF0000000000000", "f64"), ("0x7FF8000000000000", "f64"), ("1.0", "f32")])
def test_reject_nonfinite_or_wrong_scalar_type(tcg_opt, tmp_path, literal, ty):
    body = f'''%s = "tcg.constant"() {{id = "s", value = {literal} : {ty}}} : () -> {ty}
      %v0 = "tcg.add"(%a, %s) {{id = "v0"}} : (tensor<7x33xf32>, {ty}) -> tensor<7x33xf32>'''
    invoke(tcg_opt, tmp_path, simple(body), ok=False)


def test_reject_matmul_shape_and_mixed_dtype(tcg_opt, tmp_path):
    invoke(tcg_opt, tmp_path / "shape", example("matmul").replace("tensor<16x33xf16>", "tensor<15x33xf16>"), ok=False)
    invoke(tcg_opt, tmp_path / "dtype", example("residual").replace("tensor<33xf32>", "tensor<33xf16>"), ok=False)


@pytest.mark.parametrize("kind,domain,yields", [("pointwise", "7, 32", "%v0"), ("row", "7, 33", "%v0"), ("matmul", "7, 33", "%v0"), ("nonsense", "7, 33", "%v0")])
def test_reject_invalid_fusion_domains(tcg_opt, tmp_path, kind, domain, yields):
    body = f'''%v0 = "tcg.fusion"(%a) ({{
      ^bb0(%x: tensor<7x33xf32>):
        %r = "tcg.relu"(%x) {{id = "v0"}} : (tensor<7x33xf32>) -> tensor<7x33xf32>
        "tcg.yield"(%r) : (tensor<7x33xf32>) -> ()
      }}) {{kind = "{kind}", domain_shape = array<i64: {domain}>}} : (tensor<7x33xf32>) -> tensor<7x33xf32>'''
    invoke(tcg_opt, tmp_path, simple(body), ok=False)


def test_reject_duplicate_yield_aliases(tcg_opt, tmp_path):
    body = '''%v0:2 = "tcg.fusion"(%a) ({
      ^bb0(%x: tensor<7x33xf32>):
        %r = "tcg.relu"(%x) {id = "v0"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
        "tcg.yield"(%r, %r) : (tensor<7x33xf32>, tensor<7x33xf32>) -> ()
      }) {kind = "pointwise", domain_shape = array<i64: 7, 33>} : (tensor<7x33xf32>) -> (tensor<7x33xf32>, tensor<7x33xf32>)'''
    invoke(tcg_opt, tmp_path, simple(body, "%v0#0"), ok=False)


def test_missing_all_input_attrs_is_diagnostic_not_crash(tcg_opt, tmp_path):
    text = simple('''%v0 = "tcg.relu"(%a) {id = "v0"} : (tensor<7x33xf32>) -> tensor<7x33xf32>''')
    text = text.replace('{tcg.id = "arg0", tcg.strides = array<i64: 33, 1>, tcg.device = "cuda:0"}', '')
    result = invoke(tcg_opt, tmp_path, text, ok=False)
    assert result.returncode == 1
    assert "input attributes are required" in result.stderr


def test_reject_region_capture(tcg_opt, tmp_path):
    body = '''%v0 = "tcg.fusion"(%a) ({
      ^bb0(%x: tensor<7x33xf32>):
        %r = "tcg.relu"(%a) {id = "v0"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
        "tcg.yield"(%r) : (tensor<7x33xf32>) -> ()
      }) {kind = "pointwise", domain_shape = array<i64: 7, 33>} : (tensor<7x33xf32>) -> tensor<7x33xf32>'''
    invoke(tcg_opt, tmp_path, simple(body), ok=False)


def test_dce_dead_fusion_is_safe(tcg_opt, tmp_path):
    _, ir, _ = invoke(tcg_opt, tmp_path / "first", example("residual"))
    # All fusion results become dead while inputs remain legal output values.
    dead = ir.replace("return %0 :", "return %arg0 :")
    assert dead != ir
    graph, final, _ = invoke(tcg_opt, tmp_path / "dead", dead)
    assert graph["nodes"] == graph["units"] == []
    assert '"tcg.fusion"' not in final


@pytest.mark.parametrize("shape,strides", [((33,), (1,)), ((2, 3, 4, 5), (60, 20, 5, 1)), ((7, 33), (1, 7)), ((7, 33), (0, 1))])
def test_static_rank_and_readonly_strides(tcg_opt, tmp_path, shape, strides):
    tensor = "tensor<" + "x".join(map(str, shape)) + "xf32>"
    stride_attr = "array<i64: " + ", ".join(map(str, strides)) + ">"
    text = simple('''%v0 = "tcg.neg"(%a) {id = "v0"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
        %v1 = "tcg.relu"(%v0) {id = "v1"} : (tensor<7x33xf32>) -> tensor<7x33xf32>''', "%v1")
    text = text.replace("tensor<7x33xf32>", tensor).replace("array<i64: 33, 1>", stride_attr)
    graph, _, _ = invoke(tcg_opt, tmp_path, text)
    assert graph["inputs"][0]["strides"] == list(strides)
    assert graph["units"][0]["domain_shape"] == list(shape)


def test_small_broadcast_producer_has_its_own_domain(tcg_opt, tmp_path):
    text = example("residual")
    text = text.replace('%v0 = "tcg.add"', '%small = "tcg.neg"(%b) {id = "small"} : (tensor<33xf32>) -> tensor<33xf32>\n    %v0 = "tcg.add"')
    text = text.replace('"tcg.add"(%v0, %b)', '"tcg.add"(%v0, %small)')
    graph, _, _ = invoke(tcg_opt, tmp_path, text)
    assert len(graph["units"]) == 2
    assert graph["units"][0]["domain_shape"] == [33]
    assert graph["units"][1]["domain_shape"] == [7, 33]
    assert graph["units"][1]["nodes"] == ["v0", "v1", "v2"]


def test_conservative_partition_does_not_cross_external_user(tcg_opt, tmp_path):
    body = '''%v0 = "tcg.neg"(%a) {id = "v0"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
      %external = "tcg.fusion"(%v0) ({
      ^bb0(%x: tensor<7x33xf32>):
        %r = "tcg.exp"(%x) {id = "external"} : (tensor<7x33xf32>) -> tensor<7x33xf32>
        "tcg.yield"(%r) : (tensor<7x33xf32>) -> ()
      }) {kind = "pointwise", domain_shape = array<i64: 7, 33>} : (tensor<7x33xf32>) -> tensor<7x33xf32>
      %v1 = "tcg.add"(%v0, %external) {id = "v1"} : (tensor<7x33xf32>, tensor<7x33xf32>) -> tensor<7x33xf32>'''
    graph, _, _ = invoke(tcg_opt, tmp_path, simple(body, "%v1"))
    assert [unit["nodes"] for unit in graph["units"]] == [["v0"], ["external"], ["v1"]]


def test_two_layer_mlp_has_two_true_gemm_regions(tcg_opt, tmp_path):
    text = example("matmul")
    text = text.replace('}) -> tensor<7x33xf16> attributes', '}, %w2: tensor<33x33xf16> {tcg.id = "arg3", tcg.strides = array<i64: 33, 1>, tcg.device = "cuda:0"}) -> tensor<7x33xf16> attributes')
    text = text.replace('return %v2 : tensor<7x33xf16>', '''%v3 = "tcg.matmul"(%v2, %w2) {id = "v3"} : (tensor<7x33xf16>, tensor<33x33xf16>) -> tensor<7x33xf16>
      %v4 = "tcg.add"(%v3, %bias) {id = "v4"} : (tensor<7x33xf16>, tensor<33xf16>) -> tensor<7x33xf16>
      %v5 = "tcg.relu"(%v4) {id = "v5"} : (tensor<7x33xf16>) -> tensor<7x33xf16>
      return %v5 : tensor<7x33xf16>''')
    graph, _, _ = invoke(tcg_opt, tmp_path, text)
    assert len(graph["units"]) == 2
    assert [unit["kind"] for unit in graph["units"]] == ["matmul", "matmul"]
    assert [unit["nodes"] for unit in graph["units"]] == [["v0", "v1", "v2"], ["v3", "v4", "v5"]]


@pytest.mark.parametrize("name,dtype", [("residual", "f32"), ("residual", "f16"), ("residual", "bf16"), ("softmax", "f32"), ("softmax", "f16"), ("softmax", "bf16"), ("matmul", "f16"), ("matmul", "bf16")])
def test_exported_schedule_cpu_semantics(tcg_opt, tmp_path, name, dtype):
    import torch

    text = example(name).replace("f16" if name == "matmul" else "f32", dtype)
    graph, _, _ = invoke(tcg_opt, tmp_path, text)
    torch_dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[dtype]
    generator = torch.Generator().manual_seed(908)
    values = {arg["id"]: torch.randn(arg["shape"], dtype=torch_dtype, generator=generator) for arg in graph["inputs"]}
    args = [values[arg["id"]] for arg in graph["inputs"]]
    if name == "residual":
        reference = torch.relu((args[0] + args[1]) + args[2])
    elif name == "matmul":
        reference = torch.relu((args[0] @ args[1]) + args[2])
    else:
        shifted = args[0] - args[0].amax(dim=-1, keepdim=True)
        exponent = shifted.exp()
        reference = exponent / exponent.sum(dim=-1, keepdim=True)
    nodes = {node["id"]: node for node in graph["nodes"]}
    for unit in graph["units"]:
        local = {key: values[key] for key in unit["inputs"]}
        for key in unit["nodes"]:
            node = nodes[key]
            operands = [local[key] for key in node["inputs"]]
            op = node["op"]
            if op == "add": result = operands[0] + operands[1]
            elif op == "sub": result = operands[0] - operands[1]
            elif op == "div": result = operands[0] / operands[1]
            elif op == "relu": result = operands[0].relu()
            elif op == "exp": result = operands[0].exp()
            elif op == "matmul": result = operands[0] @ operands[1]
            elif op == "amax": result = operands[0].amax(dim=-1, keepdim=True)
            elif op == "sum": result = operands[0].sum(dim=-1, keepdim=True)
            else: raise AssertionError(op)
            local[key] = result.to(torch_dtype)
        # Only the declared outputs become visible to subsequent units.
        values.update({key: local[key] for key in unit["outputs"]})
    torch.testing.assert_close(values[graph["outputs"][0]], reference, rtol=0, atol=0)


def test_cli_rejects_bad_flag_and_input_overwrite(tcg_opt, tmp_path):
    bad = subprocess.run([str(tcg_opt), "--fusion", "maybe"], text=True, capture_output=True)
    assert bad.returncode != 0
    source = tmp_path / "source.mlir"
    source.write_text(example("residual"))
    result = subprocess.run([str(tcg_opt), str(source), "--output", str(source), "--json-output", str(tmp_path / "x.json"), "--dump-dir", str(tmp_path / "dumps")], text=True, capture_output=True)
    assert result.returncode != 0
    assert source.read_text() == example("residual")
