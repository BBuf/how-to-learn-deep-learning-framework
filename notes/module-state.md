# What did the checkpoint remember?

The [archived nn.Module source tour](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L18-L21) explains how a module tracks parameters. Consider a decoder that ties two projections to one weight, tracks a running scale, and caches temporary scratch state. Enumerating trainable objects and serializing named state answer different questions.

```python
from copy import deepcopy
import torch
from torch import nn

class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 3, bias=False)
        self.decoder = nn.Linear(3, 3, bias=False)
        self.decoder.weight = self.encoder.weight
        self.register_buffer("scale", torch.tensor(2.))
        self.register_buffer("scratch", torch.zeros(1), persistent=False)

m = Tied()
assert len(list(m.parameters())) == 1
state = m.state_dict()
assert set(state) == {"encoder.weight", "decoder.weight", "scale"}
frozen = deepcopy(state)
with torch.no_grad():
    m.encoder.weight.fill_(4)
    m.scale.fill_(5)
assert state["scale"].item() == 5 and frozen["scale"].item() == 2

target = Tied()
target.scratch.fill_(8)
target.load_state_dict(frozen)
assert target.encoder.weight is target.decoder.weight
torch.testing.assert_close(target.decoder.weight, frozen["encoder.weight"])
assert target.scale.item() == 2 and target.scratch.item() == 8
```

The live state dictionary contains detached tensors that still share storage with the module. Deep-copy it when tracking a best-in-memory checkpoint during training. Construct the weight tying in the destination architecture as well: values agreeing after a load do not by themselves establish parameter identity. The scratch tensor still participates in module device moves even though it has no checkpoint entry. [Module state and persistent buffers](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html#torch.nn.Module.register_buffer) · [Module implementation at v2.15.0](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/modules/module.py)
