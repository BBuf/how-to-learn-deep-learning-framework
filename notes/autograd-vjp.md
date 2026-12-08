# Follow a cotangent through a branched graph

The [original autograd walkthrough](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L15-L18) follows the engine. A useful way to debug its result is to supply a small output cotangent whose entries differ. For `y = [x₀x₁, x₀²+x₁]` and cotangent `[a,b]`, the reverse pass must add the contributions at each shared input: `[a x₁ + 2b x₀, a x₀ + b]`.

```python
import torch

def forward(x):
    return torch.stack((x[0] * x[1], x[0].square() + x[1]))

x = torch.tensor([2., 3.], dtype=torch.float64, requires_grad=True)
seed = x.new_tensor([2., -1.])
expected = x.new_tensor([2., 3.])
y = forward(x)
(vjp,) = torch.autograd.grad(y, x, grad_outputs=seed)
torch.testing.assert_close(vjp, expected)
assert x.grad is None
for step in (1, 2):
    forward(x).backward(seed)
    torch.testing.assert_close(x.grad, step * expected)
x.grad = None
forward(x).sum().backward()
torch.testing.assert_close(x.grad, x.new_tensor([7., 3.]))
```

`grad` returns the requested derivative. `backward` adds it to leaf gradient buffers; changing seeds only changes the linear combination of output rows. Each iteration builds a fresh graph so the engine can release its saved intermediates after use. For a different derivative such as a full Jacobian, choose a basis of output cotangents or an explicit Jacobian transform. [Autograd mechanics](https://docs.pytorch.org/docs/2.15/notes/autograd.html) · [torch.autograd.grad](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html)
