#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>

void rmsnorm_out(const at::Tensor&, const at::Tensor&, const at::Tensor&, double);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("rmsnorm_out", &rmsnorm_out, "Launch CUDA RMSNorm into a runtime-managed buffer");
}
