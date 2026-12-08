# Check a recomputed forward before comparing memory

During backward, checkpointing can regenerate the intermediate activations inside a chosen region. The value of a stochastic operation must agree with its original forward. A comparison that only measures forward loss will miss a changed dropout mask during recomputation.

```python
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

torch.manual_seed(41)
layer = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Dropout(0.5))
data = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 16

def sample(mode):
    x = data.clone().requires_grad_()
    torch.manual_seed(29)
    if mode == "eager":
        y = layer(x)
    else:
        y = checkpoint(layer, x, use_reentrant=False,
                       preserve_rng_state=(mode == "preserve"))
    gradients = torch.autograd.grad(y.square().sum(), (x, *layer.parameters()))
    return (y.detach(), *gradients)

eager = sample("eager")
saved = sample("preserve")
for a, b in zip(eager, saved):
    torch.testing.assert_close(a, b)
different = sample("advance")
torch.testing.assert_close(eager[0], different[0])
assert any(not torch.equal(a, b) for a, b in zip(eager[1:], different[1:]))
```

This is an eager CPU check. Mutating external state or moving data to a previously untracked device inside the region can also change the recomputation. Once derivatives agree, measure peak allocation and wall time on the intended device and shape. Saved activation bytes for one block and total process memory are different measurements.

[Original OneFlow recomputation readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L57-L81) · [PyTorch checkpoint API](https://docs.pytorch.org/docs/2.15/checkpoint.html) · [PyTorch Foundation's trade-off diagrams](https://pytorch.org/blog/activation-checkpointing-techniques/)
