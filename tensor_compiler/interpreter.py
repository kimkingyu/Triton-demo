"""Torch oracle for tests/debugging, deliberately separate from the GPU runtime.

This module is not a compiler fallback. Each original tensor node is evaluated
separately and materialized in contiguous layout before its consumers run.
"""

import torch

from .contract import GuardError, scalar_value, validate_graph

_OPS = {
    "add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div,
    "neg": torch.neg, "relu": torch.relu, "exp": torch.exp,
    "silu": torch.nn.functional.silu,
    "matmul": torch.matmul,
}


def interpret_graph(graph, inputs):
    """Evaluate a captured graph while preserving repeated/direct output aliases."""
    validate_graph(graph)
    if torch.is_autocast_enabled("cuda") and any(isinstance(value, torch.Tensor) and value.is_cuda for value in inputs):
        raise GuardError("oracle requires autocast disabled")
    if not isinstance(inputs, (tuple, list)) or len(inputs) != len(graph["inputs"]):
        raise GuardError("oracle input count mismatch")
    values = {}
    for spec, tensor in zip(graph["inputs"], inputs, strict=True):
        if not isinstance(tensor, torch.Tensor):
            raise GuardError("oracle expects tensor inputs")
        if (
            tensor.layout != torch.strided
            or tensor.is_neg()
            or tensor.is_conj()
            or list(tensor.shape) != spec["shape"]
            or list(tensor.stride()) != spec["strides"]
            or str(tensor.dtype).removeprefix("torch.") != spec["dtype"]
            or str(tensor.device) != spec["device"]
            or tensor.requires_grad
        ):
            raise GuardError(f"oracle input guard mismatch for {spec['id']}")
        values[spec["id"]] = tensor
    with torch.no_grad():
        for node in graph["nodes"]:
            if node["op"] == "constant":
                values[node["id"]] = scalar_value(node)
                continue
            args = [values[name] for name in node["inputs"]]
            if node["op"] in {"sum", "amax"}:
                result = getattr(torch, node["op"])(
                    args[0], dim=node["attrs"]["axis"], keepdim=node["attrs"]["keepdim"]
                )
            elif node["op"] == "rms_norm":
                # Native RMSNorm uses FP32 opmath for both normalization and
                # affine multiplication, with only the final result cast back.
                x, weight = args
                upcast = x.float()
                inv = torch.rsqrt(upcast.square().mean(dim=-1, keepdim=True) + node["attrs"]["eps"])
                result = ((upcast * inv) * weight.float()).to(x.dtype)
            else:
                result = _OPS[node["op"]](*args)
            values[node["id"]] = result.contiguous()
    result = tuple(values[name] for name in graph["outputs"])
    return result[0] if graph["output_kind"] == "tensor" else result
