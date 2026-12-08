# Verify the training step after restore

A model state dict can reproduce an evaluation prediction while resumed training diverges. AdamW keeps per-parameter moments and step counters. Dropout consumes random numbers. Save a checkpoint at a completed step, restore the same parameter-group structure, and compare a short continuation from that boundary. [Optimizer state loading](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.load_state_dict.html) · [Serialization](https://docs.pytorch.org/docs/2.15/generated/torch.load.html)

```python
from io import BytesIO
import torch
from torch import nn

def build():
    m = nn.Sequential(nn.Linear(4, 6), nn.Dropout(0.4), nn.Linear(6, 1))
    return m, torch.optim.AdamW(m.parameters(), lr=0.01)

x = torch.arange(12).reshape(3, 4).float() / 10
def steps(m, opt, n):
    losses = []
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        loss = m(x).square().mean()
        loss.backward()
        opt.step()
        losses.append(loss.detach().clone())
    return torch.stack(losses)

torch.manual_seed(37)
model, optimizer = build()
steps(model, optimizer, 2)
archive = BytesIO()
torch.save(dict(model=model.state_dict(), opt=optimizer.state_dict(),
                rng=torch.get_rng_state()), archive)
reference = steps(model, optimizer, 3)

def restore(with_moments):
    m, opt = build()
    archive.seek(0)
    ckpt = torch.load(archive, weights_only=True, map_location="cpu")
    m.load_state_dict(ckpt["model"])
    if with_moments:
        opt.load_state_dict(ckpt["opt"])
    torch.set_rng_state(ckpt["rng"])
    return steps(m, opt, 3), m

losses, resumed = restore(True)
assert torch.equal(losses, reference)
assert all(torch.equal(a, b) for a, b in zip(model.parameters(), resumed.parameters()))
without_moments, _ = restore(False)
assert not torch.equal(without_moments[1:], reference[1:])
```

Model construction itself advances the RNG; restore its state after creating and loading the new objects. Optimizer state follows the declared parameter-group order. In this fixed CPU example, data is constant and no other RNG is involved. For a real restart also capture data position, scheduler/scaler state and the generators used by the pipeline and devices. Validate on a trusted checkpoint created by the training job.
