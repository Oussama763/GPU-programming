import torch
from torch import nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Toy data: is the point inside the circle?
x = torch.rand(4096, 2, device=device) * 2 - 1
y = (x.pow(2).sum(dim=1) < 0.5).float().unsqueeze(1)

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
loss_fn = nn.BCEWithLogitsLoss()

for step in range(301):
    idx = torch.randint(0, len(x), (256,), device=device)
    loss = loss_fn(model(x[idx]), y[idx])   # forward
    opt.zero_grad()                         # clear old gradients
    loss.backward()                         # backward
    opt.step()                              # update weights
    if step % 100 == 0:
        print(step, round(loss.item(), 4))

with torch.no_grad():
    acc = ((model(x) > 0) == (y > 0.5)).float().mean().item()
print("accuracy", round(acc, 3))
