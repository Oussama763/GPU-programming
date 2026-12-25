import torch
from torch.utils.cpp_extension import load

ops = load(name="square_op", sources=["square_op.cu"], verbose=True)  # compiles on first run

class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return ops.square(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * 2 * x                  # chain rule: d(x^2)/dx = 2x

x = torch.randn(1000, device="cuda", requires_grad=True)
y = Square.apply(x)
y.sum().backward()
assert torch.allclose(y, x**2) and torch.allclose(x.grad, 2 * x)
print("custom op matches PyTorch")
