"""Backend selection and optional-dependency boundaries need no TileLang import."""

import importlib.metadata
import sys

import pytest
import torch

from tensor_compiler import CompileError, compile_program, make_backend
from tensor_compiler.execution import dependency_versions, validate_backend


@pytest.mark.parametrize("target", ["", "auto", "cuda", None, True, 1, []])
def test_explicit_backend_required(target):
    with pytest.raises(CompileError, match="backend_target"):
        compile_program(torch.relu, (torch.ones(2, device="cuda"),), backend_target=target)


@pytest.mark.parametrize("options", [True, [], {"tile": 32}, {"num_stages": True},
                                      {"num_stages": 0}, {"num_stages": 4}, {"num_stages": 2.0}])
def test_backend_options_are_closed_and_typed(options):
    with pytest.raises(CompileError, match="backend_options|num_stages"):
        make_backend(backend_options=options)


def test_backend_default_options_are_copied():
    options = {"num_stages": 1}
    backend = make_backend(backend_options=options)
    options["num_stages"] = 3
    assert backend.backend_target == "triton"
    assert backend.backend_options == {"num_stages": 1}
    assert validate_backend("triton") == ("triton", {"num_stages": 2})


def test_triton_metadata_does_not_import_tilelang():
    before = "tilelang" in sys.modules
    versions = dependency_versions("triton")
    assert set(versions) == {"triton"}
    assert ("tilelang" in sys.modules) == before


def test_missing_tilelang_dependency_never_falls_back(monkeypatch):
    original = importlib.metadata.version

    def version(name):
        if name == "tilelang":
            raise importlib.metadata.PackageNotFoundError(name)
        return original(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    with pytest.raises(CompileError, match="no fallback"):
        compile_program(torch.relu, (torch.ones(2, device="cuda"),), backend_target="tilelang")
