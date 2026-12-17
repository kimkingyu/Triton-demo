// Adapted from cuda/W04-S02_rmsnorm.cu: one CTA per row, FP32 opmath.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr int block_size = 256;

template <typename Element>
__global__ void rmsnorm_rows(const Element* x, const Element* weight, Element* out,
                             int width, float eps) {
    const int lane = threadIdx.x;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * width;
    __shared__ float partial[block_size];
    __shared__ float scale;
    float sum = 0.0f;
    for (int col = lane; col < width; col += block_size) {
        const float v = static_cast<float>(x[base + col]);
        sum += v * v;
    }
    partial[lane] = sum;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    if (lane == 0) scale = rsqrtf(partial[0] / width + eps);
    __syncthreads();
    for (int col = lane; col < width; col += block_size) {
        const float y = static_cast<float>(x[base + col]) * scale *
                        static_cast<float>(weight[col]);
        out[base + col] = static_cast<Element>(y);
    }
}
} // namespace

void rmsnorm_out(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& out,
                 double epsilon) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device() && x.device() == out.device(),
                "CUDA RMSNorm requires a single CUDA device");
    TORCH_CHECK(x.layout() == at::kStrided && weight.layout() == at::kStrided &&
                out.layout() == at::kStrided && x.is_contiguous() &&
                weight.is_contiguous() && out.is_contiguous(), "expected contiguous strided tensors");
    TORCH_CHECK(x.scalar_type() == weight.scalar_type() && x.scalar_type() == out.scalar_type() &&
                (x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf),
                "CUDA RMSNorm supports matching FP32/FP16 tensors");
    TORCH_CHECK(x.dim() > 0 && x.numel() > 0 && x.sizes() == out.sizes() &&
                weight.dim() == 1 && weight.size(0) == x.size(-1), "invalid RMSNorm shape");
    TORCH_CHECK(!out.is_alias_of(x) && !out.is_alias_of(weight), "output must not alias an input");
    const auto width = x.size(-1);
    const auto rows = x.numel() / width;
    const auto eps = static_cast<float>(epsilon);
    TORCH_CHECK(width <= 65536 && rows <= INT32_MAX && std::isfinite(eps) && eps > 0,
                "unsupported RMSNorm extent or epsilon");
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    if (x.scalar_type() == at::kFloat) {
        rmsnorm_rows<float><<<rows, block_size, 0, stream>>>(
            x.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(), width, eps);
    } else {
        rmsnorm_rows<at::Half><<<rows, block_size, 0, stream>>>(
            x.data_ptr<at::Half>(), weight.data_ptr<at::Half>(), out.data_ptr<at::Half>(), width, eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
