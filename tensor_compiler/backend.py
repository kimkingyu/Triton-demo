"""torch.compile 自定义后端适配器，不执行 gm.forward 或 eager fallback。"""

from .compiler import compile_program
from .contract import CompileError
from .execution import validate_backend


class TensorCompilerBackend:
    def __init__(self, *, fusion=True, cache=True, artifact_root=None,
                 backend_target="triton", backend_options=None, reuse_buffers=False, cuda_rmsnorm=False):
        if type(reuse_buffers) is not bool:
            raise CompileError("reuse_buffers must be bool")
        if type(cuda_rmsnorm) is not bool:
            raise CompileError("cuda_rmsnorm must be bool")
        self.cuda_rmsnorm = cuda_rmsnorm
        self.reuse_buffers = reuse_buffers
        self.fusion = fusion
        self.cache = cache
        self.artifact_root = artifact_root
        self.backend_target, self.backend_options = validate_backend(backend_target, backend_options)
        self.programs = []

    @property
    def compilation_count(self):
        return len(self.programs)

    def __call__(self, gm, example_inputs):
        program = compile_program(gm, example_inputs, fusion=self.fusion, cache=self.cache,
                                  artifact_root=self.artifact_root, backend_target=self.backend_target,
                                  backend_options=self.backend_options, reuse_buffers=self.reuse_buffers,
                                  cuda_rmsnorm=self.cuda_rmsnorm)
        self.programs.append(program)
        return program


def make_backend(*, fusion=True, cache=True, artifact_root=None,
                 backend_target="triton", backend_options=None, reuse_buffers=False, cuda_rmsnorm=False):
    return TensorCompilerBackend(fusion=fusion, cache=cache, artifact_root=artifact_root,
                                 backend_target=backend_target, backend_options=backend_options,
                                 reuse_buffers=reuse_buffers, cuda_rmsnorm=cuda_rmsnorm)
