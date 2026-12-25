#include <torch/extension.h>

__global__ void square_kernel(const float* in, float* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * in[i];
}

torch::Tensor square(const torch::Tensor& input) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32,
                "square expects a float32 CUDA tensor");
    auto x = input.contiguous();             // our kernel assumes no gaps in memory
    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n > 0)
        square_kernel<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("square", &square); }
