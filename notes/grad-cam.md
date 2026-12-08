# Inspect a class score at an intermediate feature map

Grad-CAM weights channel `k` by the spatial mean of the gradient of one class score with respect to that channel's activations. The [archived hook example](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L9-L11) is a starting point. A forward hook can retain the actual feature tensor for one call. Request its derivative directly to avoid changing the classifier's parameter gradient buffers.

```python
import torch
from torch import nn

conv = nn.Conv2d(1, 2, 1, bias=False)
with torch.no_grad():
    conv.weight.copy_(torch.tensor([1., 2.]).reshape(2, 1, 1, 1))
head = torch.tensor([[3., -1.], [-1., 2.]])
image = torch.tensor([[[[1., 2.], [3., 4.]]]])
seen = []
handle = conv.register_forward_hook(lambda module, inputs, output: seen.append(output))
try:
    for target, multiplier in [(0, 1.), (1, 3.)]:
        seen.clear()
        scores = conv(image).mean((2, 3)) @ head.T
        feature, = seen
        gradient, = torch.autograd.grad(scores[0, target], feature)
        weights = gradient.mean((2, 3), keepdim=True)
        cam = (feature * weights).sum(1).relu()
        torch.testing.assert_close(cam, image[:, 0] * multiplier / 4)
        assert conv.weight.grad is None
finally:
    handle.remove()
```

Here `d score / d feature` equals the class coefficient divided by four because the classifier averages four pixels. Swapping the class changes both coefficients and the resulting map. On a real network, choose a **spatial** feature map, keep autograd enabled, release saved features between requests, and decide which invocation to capture if a layer is reused. [Grad-CAM paper](https://arxiv.org/abs/1610.02391) · [Module forward hooks](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)
