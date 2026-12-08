# Check the dispatcher contract and the derivative

The [archived extension article](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L21-L24) traces C++/CUDA registration. A small CPU NumPy operation lets you study the same public integration points without a compiler toolchain. This lesson defines a functional square-plus-one op with fresh output storage, an abstract fake implementation and an explicit derivative.

```python
import numpy as np
import torch

@torch.library.custom_op("framework_notes::square_plus_one", mutates_args=(),
                         device_types="cpu")
def op(x: torch.Tensor) -> torch.Tensor:
    result = np.square(x.detach().numpy()) + 1
    return torch.from_numpy(np.array(result, order="C", copy=True))

@op.register_fake
def fake(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)

def save(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])

def backward(ctx, incoming):
    x, = ctx.saved_tensors
    return incoming * (2 * x).conj()

op.register_autograd(backward, setup_context=save)
x = torch.tensor([0.5, -2., 3.], dtype=torch.float64, requires_grad=True)
for sample in (x, x[:1].reshape(()), x.repeat(2, 1).T):
    torch.library.opcheck(op, (sample,))
assert torch.autograd.gradcheck(op, (x,))
torch.testing.assert_close(op(x), x.square() + 1)
torch.testing.assert_close(torch.compile(op, fullgraph=True, backend="eager")(x), op(x))
```

`opcheck` exercises schema, fake-tensor and autograd/compilation integration. A derivative with the wrong coefficient can still have the correct tensor metadata. `gradcheck` compares it to finite differences. For a production registration specify supported dtypes, layouts and devices, and test the fake kernel against those actual output strides. This NumPy exercise covers float64 inputs on CPU, including scalar and transposed samples. [Custom operator guide](https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html) · [Library API and opcheck](https://docs.pytorch.org/docs/2.15/library.html)
