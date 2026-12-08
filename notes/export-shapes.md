# State the input contract before exporting

The [TorchScript readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L24-L28) cover the tracer and its rewrites. For a new ahead-of-time deployment experiment, use `torch.export` to record tensor computation and the conditions required by that graph. Two example tensors with the same batch size do not specify that future batch sizes may vary together; express that constraint explicitly.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch import nn

class AddBias(nn.Module):
    def forward(self, rows, weights):
        return rows + weights[:, None]

model = AddBias()
batch = torch.export.Dim("batch", min=2, max=8)
ep = torch.export.export(model, (torch.ones(3, 4), torch.ones(3)),
                         dynamic_shapes=({0: batch}, {0: batch}))
with TemporaryDirectory() as folder:
    path = Path(folder) / "bias.pt2"
    torch.export.save(ep, path)
    restored = torch.export.load(path).module()
    for n in (2, 5, 8):
        xs = torch.arange(n * 4).reshape(n, 4).float()
        ws = torch.arange(n).float()
        torch.testing.assert_close(restored(xs, ws), model(xs, ws))
    for shape, n in [((9, 4), 9), ((4, 3), 4), ((4, 4), 3)]:
        try:
            restored(torch.ones(shape), torch.ones(n))
        except (AssertionError, RuntimeError, ValueError):
            continue
        raise AssertionError((shape, n))
```

The second dimension of `rows` stays fixed at four. The shared `Dim` ties the first dimension of each argument to the other, even if broadcasting in eager mode would permit some cases. Record legal ranges from the serving request contract. Load exported artifacts from trusted producers in a compatible runtime; this example only reads the file it just wrote. [Export programming model](https://docs.pytorch.org/docs/2.15/export.html) · [Export API and serialization](https://docs.pytorch.org/docs/2.15/export/api_reference.html)
