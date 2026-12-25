import os
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

use_cuda = torch.cuda.is_available()
dist.init_process_group("nccl" if use_cuda else "gloo")
rank, world = dist.get_rank(), dist.get_world_size()
local_rank = int(os.environ["LOCAL_RANK"])       # set by torchrun
if use_cuda:
    torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")

torch.manual_seed(0)                             # same data in every process
x = torch.randn(4096, 16)
y = x.sum(dim=1, keepdim=True)
data = TensorDataset(x, y)
sampler = DistributedSampler(data)               # gives each rank a different slice
loader = DataLoader(data, batch_size=64, sampler=sampler)

model = DDP(nn.Linear(16, 1).to(device), device_ids=[local_rank] if use_cuda else None)
opt = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(3):
    sampler.set_epoch(epoch)                     # reshuffle each epoch
    for xb, yb in loader:
        loss = nn.functional.mse_loss(model(xb.to(device)), yb.to(device))
        opt.zero_grad()
        loss.backward()                          # DDP averages gradients here
        opt.step()
    if rank == 0:
        print(f"epoch {epoch}: loss {loss.item():.6f} on {world} processes")

dist.destroy_process_group()
