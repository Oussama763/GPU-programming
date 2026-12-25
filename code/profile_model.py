import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

device = "cuda" if torch.cuda.is_available() else "cpu"
model = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024)).to(device)
x = torch.randn(256, 1024, device=device)

activities = [ProfilerActivity.CPU]
if device == "cuda":
    activities.append(ProfilerActivity.CUDA)

with profile(activities=activities) as prof:
    for _ in range(10):
        with torch.autocast(device, dtype=torch.bfloat16):   # mixed precision
            loss = model(x).square().mean()
        loss.backward()

print(prof.key_averages().table(sort_by=f"self_{device}_time_total", row_limit=8))
