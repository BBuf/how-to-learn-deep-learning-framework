# Verify a fold/unfold implementation on overlapping windows

For a two-dimensional image, `unfold` writes each sliding patch to one column. A pixel included in multiple patches appears in multiple columns. `fold` adds those entries when they return to the same image location. With a 2 × 2 window, stride one and no padding, corners, edges and interior pixels have different multiplicities. A round trip needs that divisor. [Original OneFlow implementation and alignment readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L83-L95) · [OneFlow operator inference](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/user/ops/unfold_fold_op.cpp)

The following PyTorch CPU reference compares the round trip with a count matrix written by hand. It then uses distinct values for every column entry to exercise the adjoint identity and backward path.

```python
import torch
from torch.nn import functional as F

x = torch.arange(1., 13., dtype=torch.float64).reshape(1, 1, 3, 4).requires_grad_()
unfold = lambda a: F.unfold(a, kernel_size=(2, 2), stride=1)
fold = lambda a: F.fold(a, output_size=(3, 4), kernel_size=(2, 2), stride=1)
cols = unfold(x)
assert cols.shape == (1, 4, 6)
counts = x.new_tensor([[1, 2, 2, 1], [2, 4, 4, 2], [1, 2, 2, 1]])
torch.testing.assert_close(fold(cols), x * counts)
weights = torch.arange(cols.numel(), dtype=x.dtype).reshape_as(cols)
lhs, rhs = (cols * weights).sum(), (x * fold(weights)).sum()
torch.testing.assert_close(lhs, rhs)
dx, = torch.autograd.grad(lhs, x)
torch.testing.assert_close(dx, fold(weights))
```

OneFlow's `Unfold::Apply` calls fold on output gradients and passes the saved spatial parameters. Its `Fold::Apply` calls unfold. When forward values line up but gradients disagree, compare kernel size, dilation, stride, padding and the original spatial output size passed in backward. For larger strides some pixels may have zero coverage; dividing by the count at those locations cannot recover the input. [Unfold backward](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/autograd/gradient_funcs/unfold.cpp) · [Fold backward](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/autograd/gradient_funcs/fold.cpp) · [Reference operator](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Fold.html)
