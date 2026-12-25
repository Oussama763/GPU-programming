import time
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
a = torch.rand(2000, 2000, device=device)

def sync():
    if device == "cuda":
        torch.cuda.synchronize()   # wait until the GPU has really finished

a @ a                              # warm-up run, not timed
sync()
start = time.perf_counter()
for _ in range(10):
    a @ a
sync()
print(device, (time.perf_counter() - start) / 10 * 1000, "ms per matmul")
