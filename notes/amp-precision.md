# Inspect the gradient at the AMP boundary

Autocast chooses a compute dtype by operation. Gradient scaling multiplies the loss before backward and removes that factor before the optimizer consumes the gradients. Using `torch.amp.autocast` and `torch.amp.GradScaler` makes the device explicit. The CPU example enables the scaler deliberately to expose its arithmetic; ordinary CPU BF16 training commonly uses autocast alone. [Archived AMP article](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L21-L24) · [AMP API](https://docs.pytorch.org/docs/2.15/amp.html) · [Accumulation and clipping](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)

```python
import torch
from torch import nn

model = nn.Linear(2, 1, bias=False)
with torch.no_grad():
    model.weight.copy_(torch.tensor([[1., -2.]]))
optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
scaler = torch.amp.GradScaler("cpu", init_scale=16.)
xs = torch.tensor([[1., 2.], [3., 1.], [2., -1.], [0., 1.]])
ys = torch.tensor([[1.], [0.], [2.], [-1.]])
start = model.weight.detach().clone()
expected = 2 * ((xs @ start.T - ys).T @ xs) / len(xs)

for x, y in zip(xs.chunk(2), ys.chunk(2)):
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        prediction = model(x)
        assert prediction.dtype == torch.bfloat16
        loss = (prediction.float() - y).square().sum() / len(xs)
    scaler.scale(loss).backward()
assert model.weight.dtype == model.weight.grad.dtype == torch.float32
torch.testing.assert_close(model.weight.grad, expected * scaler.get_scale())
scaler.unscale_(optimizer)
torch.testing.assert_close(model.weight.grad, expected)
norm_before_clip = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
torch.testing.assert_close(norm_before_clip, expected.norm())
clipped = model.weight.grad.clone()
scaler.step(optimizer)
scaler.update()
torch.testing.assert_close(model.weight, start - 0.25 * clipped)
```

Keep the same scale while accumulating one effective batch. Call `unscale_` once per optimizer after all its microbatches, clip the unscaled values, then step and update. The example uses small exactly representable inputs to make the algebra inspectable. For an actual model, measure numerical differences with deployment dtypes and shapes; autocast policies depend on the device.
