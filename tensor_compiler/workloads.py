"""固定验收子图；表达式是前端输入，不是后端硬编码识别模板。"""

import torch


def residual_relu(x, residual, bias):
    return torch.relu(x + residual + bias)


def softmax_decomposed(x):
    shifted = x - torch.amax(x, dim=-1, keepdim=True)
    numerator = torch.exp(shifted)
    return numerator / torch.sum(numerator, dim=-1, keepdim=True)


def matmul_relu(a, b, bias):
    return torch.relu(a @ b + bias)


def tiny_mlp(x, w1, b1, w2, b2):
    hidden = torch.relu(x @ w1 + b1)
    return torch.relu(hidden @ w2 + b2)


def rms_norm_workload(x, weight):
    return torch.nn.functional.rms_norm(x, (weight.shape[0],), weight, eps=1e-6)


def swiglu(gate, up):
    return torch.nn.functional.silu(gate) * up


def ffn(x, weight, w_gate, w_up, w_down):
    u = torch.nn.functional.rms_norm(x, (weight.shape[0],), weight, eps=1e-6)
    return x + (torch.nn.functional.silu(u @ w_gate) * (u @ w_up)) @ w_down


DUAL_WORKLOADS = {"norm": rms_norm_workload, "swiglu": swiglu, "ffn": ffn}


WORKLOADS = {"residual": residual_relu, "softmax": softmax_decomposed, "matmul": matmul_relu, "mlp": tiny_mlp}


def benchmark_cases():
    cases = []
    for dtype in ("float32", "float16", "bfloat16"):
        cases.append({"name": "residual", "dtype": dtype, "dimensions": [128, 257]})
        cases.append({"name": "softmax", "dtype": dtype, "dimensions": [128, 257]})
    for dtype in ("float16", "bfloat16"):
        cases.append({"name": "matmul", "dtype": dtype, "dimensions": [128, 128, 128]})
        cases.append({"name": "mlp", "dtype": dtype, "dimensions": [64, 128, 128, 64]})
    return cases


def make_inputs(case, *, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dtype = getattr(torch, case["dtype"])
    dimensions = case["dimensions"]

    def tensor(shape):
        return torch.randn(shape, device="cuda", dtype=dtype) * 0.1

    if case["name"] == "norm":
        return tensor(tuple(dimensions)), tensor((dimensions[-1],))
    if case["name"] == "swiglu":
        return tensor(tuple(dimensions)), tensor(tuple(dimensions))
    if case["name"] == "ffn":
        m, k, h = dimensions
        return tensor((m, k)), tensor((k,)), tensor((k, h)), tensor((k, h)), tensor((h, k))
    if case["name"] == "residual":
        m, n = dimensions
        return tensor((m, n)), tensor((m, n)), tensor((n,))
    if case["name"] == "softmax":
        return (tensor(tuple(dimensions)),)
    if case["name"] == "matmul":
        m, k, n = dimensions
        return tensor((m, k)), tensor((k, n)), tensor((n,))
    if case["name"] == "mlp":
        m, k, h, n = dimensions
        return tensor((m, k)), tensor((k, h)), tensor((h,)), tensor((h, n)), tensor((n,))
    raise ValueError(f"unknown workload: {case['name']}")
